"""Slurm-like commands: ``mdbench submit | queue | watch | stop | resume | cancel | hold |
release | acct | plan | sched {start,stop,status} | resources``.

Typical use::

    mdbench submit configs/x.yml --cpus 4c8t --gpu 100 --mem-leave 8G --start
    mdbench submit configs/y.yml --preset full --time 415m --start
    mdbench submit configs/z.yml --split --cpus 4t --gpu 50 --start   # legs/windows as jobs
    mdbench queue                 # one line per job
    mdbench watch                 # live progress of running jobs (Ctrl-C leaves, job keeps going)
    mdbench stop 3                # pause job 3 at its next restart point
    mdbench resume 3 --time 2h    # put it back in the queue, optionally with new resources
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from mdbench import REPO_ROOT, parts, progress
from mdbench.sched import db
from mdbench.sched.daemon import daemon_pid, is_done, pid_alive, read_status
from mdbench.sched.planner import Item, estimate, plan
from mdbench.sched.resources import (
    GIB,
    PRESETS,
    Request,
    build_request,
    cpu_topology,
    format_cpu_list,
    mem_total_bytes,
    on_ac_power,
    parse_size_gb,
)

ASK_FIRST_MIN = 6 * 60  # CLAUDE.md rule 6
COMBINE_EST_MIN = 10.0  # MBAR and bootstraps on the CPU; the planner needs some number


# ------------------------------------------------------------------------- parsing


def parse_minutes(text: str | None) -> float | None:
    """``"415"``/``"415m"``/``"6h"``/``"1h30m"``/``"none"`` -> minutes (None = no limit)."""
    if text is None:
        return None
    s = str(text).strip().lower()
    if s in ("none", "0", "inf", "unlimited", ""):
        return None
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m?)?", s)
    if not m or not (m.group(1) or m.group(2)):
        raise argparse.ArgumentTypeError(f"cannot read a duration from {text!r} (e.g. 415m, 6h)")
    return float(m.group(1) or 0) * 60 + float(m.group(2) or 0)


def _minutes_or_zero(text: str) -> float:
    return parse_minutes(text) or 0.0


def _add_resource_args(p: argparse.ArgumentParser, defaults: bool) -> None:
    g = p.add_argument_group("resources (see `mdbench resources`)")
    g.add_argument("--preset", choices=sorted(PRESETS), help="full | background; flags override")
    g.add_argument("--cpus", help="4c8t, 8t, 6e, 2p, all, 0-7 ...")
    g.add_argument("--gpu", type=int, help="GPU share in percent (0 = no GPU)")
    g.add_argument("--vram", type=parse_size_gb, help="VRAM cap, e.g. 2G")
    g.add_argument("--mem", type=parse_size_gb, help="memory cap for the job, e.g. 12G")
    g.add_argument(
        "--mem-leave", type=parse_size_gb, help="memory to keep free for you; the job gets the rest"
    )
    g.add_argument("--nice", type=int, help="0 (normal) to 19 (lowest)")
    g.add_argument("--on-battery", choices=("pause", "run"))
    g.add_argument("--time", type=parse_minutes, help="time limit per start: 415m, 6h, none")
    g.add_argument(
        "--min-slice",
        type=_minutes_or_zero,
        help="with a session budget: do not start with less time left (default 60m)",
    )
    g.add_argument("--grace", type=parse_minutes, help="ABFE: may overrun to a checkpoint")


def _overrides(a: argparse.Namespace) -> dict[str, Any]:
    o = {
        "cpus": a.cpus,
        "gpu": a.gpu,
        "vram_gb": a.vram,
        "mem_gb": a.mem,
        "mem_leave_gb": a.mem_leave,
        "nice": a.nice,
        "on_battery": a.on_battery,
        "min_slice_min": a.min_slice,
        "grace_min": a.grace,
    }
    return o


def _env_for(cfg: dict[str, Any]) -> str:
    """Which micromamba env runs a config (docs/RUNBOOK.md): ABFE -> fe, L4 -> ml."""
    if str(cfg.get("level", "")).upper() == "L4":
        return "mdbench-ml"
    method = str(cfg.get("method", ""))
    if method.startswith("abfe") or method == "cavity_water_abfe":
        return "mdbench-fe"
    return "mdbench-md"


# ------------------------------------------------------------------------- format


def _fmt_min(m: float | None) -> str:
    if m is None:
        return "?"
    if m < 1:
        return f"{m * 60:.0f} s"
    if m < 90:
        return f"{m:.0f} min"
    return f"{int(m // 60)} h {int(m % 60):02d} m"


def _bar(frac: float, width: int = 20) -> str:
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    return "█" * full + "░" * (width - full)


def _short_req(r: Request) -> str:
    mem = f"{r.mem_gb:g}G" if r.mem_gb is not None else f"leave {r.mem_leave_gb:g}G"
    t = "∞" if r.time_limit_min is None else _fmt_min(r.time_limit_min)
    return f"{r.cpus} · gpu {r.gpu}% · {mem} · {t}"


def _rate(prog: dict[str, Any]) -> float | None:
    """Overall fraction per second in this session's production, if there is enough data."""
    t0, f0 = prog.get("rate_t0_unix"), prog.get("rate_f0")
    t1, f1 = prog.get("updated_unix"), prog.get("overall")
    if None in (t0, f0, t1, f1) or float(t1) - float(t0) < 60 or float(f1) <= float(f0):
        return None
    return (float(f1) - float(f0)) / (float(t1) - float(t0))


def _eta(con: sqlite3.Connection, j: sqlite3.Row, prog: dict[str, Any]) -> tuple[float | None, str]:
    """Minutes left and where the number comes from."""
    r = _rate(prog) if j["state"] == "running" else None
    if r:
        return (1.0 - float(prog.get("overall") or 0.0)) / r / 60.0, "now"
    e = estimate(con, j)
    return e.remaining_min, e.source


# ------------------------------------------------------------------------- commands


def cmd_submit(a: argparse.Namespace) -> int:
    from mdbench.config import config_hash, load_config, run_dir
    from mdbench.registry import is_pausable, load_branch

    cfg_path = Path(a.config)
    if not cfg_path.is_absolute():
        cfg_path = (Path.cwd() / cfg_path).resolve()
    cfg = load_config(cfg_path)
    load_branch(cfg["branch"])
    key = (cfg["branch"], cfg["system"], cfg["level"], cfg["method"])
    pausable = is_pausable(*key)
    req = build_request(a.preset, time_limit_min=a.time, **_overrides(a))
    req.validate()
    if req.time_limit_min is not None and not pausable:
        print(
            f"refused: {'/'.join(key)} cannot pause, so a time limit would lose the run. "
            "Submit it without --time.",
            file=sys.stderr,
        )
        return 2
    env = a.env or _env_for(cfg)
    if not (Path.home() / "micromamba" / "envs" / env).exists():
        print(f"refused: environment {env} does not exist (see CLAUDE.md)", file=sys.stderr)
        return 2
    con = db.connect()
    chash = config_hash(cfg)
    probe = {"branch": cfg["branch"], "chash": chash}
    if is_done(probe):  # type: ignore[arg-type]
        print(
            f"refused: results/{cfg['branch']}.parquet already has this config's rows "
            f"(config_hash {chash})",
            file=sys.stderr,
        )
        return 2
    dup = con.execute(
        f"SELECT id, state FROM jobs WHERE chash=? AND state IN ({','.join('?' * len(db.ACTIVE))})",
        (chash, *db.ACTIVE),
    ).fetchone()
    if dup:
        print(
            f"refused: job {dup['id']} ({dup['state']}) already runs this config; use "
            f"`mdbench resume {dup['id']}`",
            file=sys.stderr,
        )
        return 2
    after = ",".join(str(int(x)) for x in (a.after or "").split(",") if x.strip())
    for d in db.deps({"after": after}):  # type: ignore[arg-type]
        db.job(con, d)  # raises if unknown
    rel = os.path.relpath(cfg_path, REPO_ROOT)
    name = a.name or cfg_path.stem

    def insert(request: Request, **cols: Any) -> int:
        row = {
            "name": name,
            "config": rel,
            "env": env,
            "branch": cfg["branch"],
            "key": "/".join(key),
            "chash": chash,
            "rundir": str(run_dir(cfg)),
            "pausable": int(pausable),
            "request": request.to_json(),
            "priority": int(a.priority),
            "after": after,
            "est_min": a.est,
            "state": "held" if a.hold else "pending",
            "reason": "held at submit" if a.hold else "",
            "submitted_utc": db.now_utc(),
            "updated_utc": db.now_utc(),
            **cols,
        }
        cur = con.execute(
            f"INSERT INTO jobs ({', '.join(row)}) VALUES ({','.join('?' * len(row))})",
            tuple(row.values()),
        )
        return int(cur.lastrowid)

    if a.split:
        try:
            with db.tx(con):
                ids = _insert_split(cfg, run_dir(cfg), req, insert, name, after, a.est)
        except parts.PartsError as err:
            print(f"refused: {err}", file=sys.stderr)
            return 2
        print(f"{name}: {len(ids) - 1} part job(s) and a combine job  [{'/'.join(key)}, env {env}]")
        for jid, label in ids:
            print(f"  job {jid}: {label}")
        print(f"  resources  each part: {req.describe()}")
        print("  rows       appended by the combine job, once every part is done")
        if len(ids) > 2 and req.mem_gb is None:
            print(
                "  note       --mem-leave gives one job all the memory that is left, so parts "
                "run one at a time; use --mem to run them side by side"
            )
        if a.start:
            _ensure_daemon(quiet=False)
        elif daemon_pid() is None:
            print("  scheduler  not running: `mdbench sched start` (or submit with --start)")
        return 0
    with db.tx(con):
        jid = insert(req)
    j = db.job(con, jid)
    e = estimate(con, j)
    print(f"job {jid}: {name}  [{'/'.join(key)}, env {env}]")
    print(f"  resources  {req.describe()}")
    if e.remaining_min is not None:
        print(
            f"  estimate   {_fmt_min(e.remaining_min)} left ({e.source}"
            f"{', at ' + format(e.fraction, '.0%') + ' done' if e.fraction else ''})"
        )
    else:
        print("  estimate   unknown (no history; pass --est to help the planner)")
    if not pausable:
        print("  note       this runner cannot pause: a stop loses the session's work")
    from mdbench.config import load_raw

    has_md = "md" in load_raw(cfg_path)  # only configs that run MD (defaults add md to all)
    plat = str(cfg.get("md", {}).get("platform", "")).upper()
    if req.gpu == 0 and has_md and plat in ("CUDA", "OPENCL"):
        fb = cfg.get("md", {}).get("fallback_platform")
        print(
            f"  warning    --gpu 0 but the config runs MD on {cfg['md']['platform']} "
            f"(fallback: {fb or 'none, it will fail'})"
        )
    if a.start:
        _ensure_daemon(quiet=False)
    elif daemon_pid() is None:
        print("  scheduler  not running: `mdbench sched start` (or submit with --start)")
    return 0


def _insert_split(
    cfg: dict[str, Any],
    rundir: Path,
    req: Request,
    insert: Callable[..., int],
    name: str,
    after: str,
    est_min: float | None,
) -> list[tuple[int, str]]:
    """Queue one job per unfinished part, then the combine job that waits for all of them."""
    needs = parts.spec_for(cfg).needs
    todo = parts.missing(cfg, rundir)
    ids: dict[str, int] = {}
    out = []
    for p in todo:
        waits = [str(ids[n]) for n in needs(cfg, p) if n in ids]
        ids[p] = insert(
            req,
            name=f"{p}:{name}",
            part=p,
            rundir=str(parts.part_dir(rundir, p)),
            after=",".join([x for x in (after, *waits) if x]),
            est_min=est_min / len(todo) if est_min else None,
        )
        out.append((ids[p], p + (f"  (after job {', '.join(waits)})" if waits else "")))
    cpu_only = replace(req, gpu=0, vram_gb=None, time_limit_min=None, grace_min=0.0)
    jid = insert(
        cpu_only,
        name=f"combine:{name}",
        part=parts.COMBINE,
        pausable=0,
        after=",".join([x for x in (after, *map(str, ids.values())) if x]),
        est_min=COMBINE_EST_MIN,
    )
    return [*out, (jid, "combine  (after all parts, no GPU)")]


def _ensure_daemon(quiet: bool = True, extra: list[str] | None = None) -> int | None:
    pid = daemon_pid()
    if pid:
        if not quiet:
            print(f"  scheduler  running (pid {pid})")
        return pid
    log = db.sched_dir() / "daemon.log"
    cmd = [sys.executable, "-m", "mdbench", "sched", "start", "--foreground", *(extra or [])]
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    with log.open("ab") as fh:
        subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    for _ in range(50):
        time.sleep(0.2)
        pid = daemon_pid()
        if pid:
            print(f"  scheduler  started (pid {pid}, log {log})")
            return pid
    print(f"  scheduler  did not start; see {log}", file=sys.stderr)
    return None


def cmd_queue(a: argparse.Namespace) -> int:
    con = db.connect()
    rows = db.jobs(con) if a.all else db.jobs(con, db.ACTIVE)
    if not a.all:
        recent = [j for j in db.jobs(con, db.FINAL) if _age_h(j["updated_utc"]) < 24]
        rows = sorted(rows + recent, key=lambda j: j["id"])
    pid = daemon_pid()
    print(
        f"scheduler: {'running, pid ' + str(pid) if pid else 'stopped'} · power: "
        f"{_power()} · {len(rows)} job(s)"
    )
    if not rows:
        return 0
    print(
        f"{'ID':>3}  {'NAME':28} {'STATE':9} {'PRI':>3}  {'PROGRESS':>8}  {'LEFT':>10}  "
        f"{'RESOURCES':34} REASON"
    )
    for j in rows:
        prog = progress.read(j["rundir"])
        frac = 1.0 if j["state"] == "done" else float(prog.get("overall") or 0.0)
        left, src = _eta(con, j, prog) if j["state"] not in db.FINAL else (0.0, "")
        left_s = (
            "—"
            if j["state"] in db.FINAL
            else _fmt_min(left)
            + ("*" if src not in ("now", "measured") and left is not None else "")
        )
        print(
            f"{j['id']:>3}  {j['name'][:28]:28} {j['state']:9} {j['priority']:>3}  "
            f"{frac:>7.1%}  {left_s:>10}  {_short_req(Request.from_json(j['request']))[:34]:34} "
            f"{j['reason']}"
        )
    print("(* = estimate from history or --est, not yet measured)")
    return 0


def _age_h(utc: str) -> float:
    try:
        return (time.time() - datetime.fromisoformat(utc).timestamp()) / 3600
    except ValueError:
        return 0.0


def _power() -> str:
    ac = on_ac_power()
    return "mains" if ac else ("battery" if ac is False else "unknown")


def _cgroup_dir(pid: int) -> Path | None:
    try:
        line = Path(f"/proc/{pid}/cgroup").read_text().strip().splitlines()[0]
    except (OSError, IndexError):
        return None
    d = Path("/sys/fs/cgroup") / line.split("::", 1)[-1].lstrip("/")
    return d if d.exists() else None


def _cpu_usec(pid: int) -> float | None:
    d = _cgroup_dir(pid)
    if d is not None and d.name.startswith("mdbench-job"):
        try:
            for ln in (d / "cpu.stat").read_text().splitlines():
                if ln.startswith("usage_usec"):
                    return float(ln.split()[1])
        except OSError:
            pass
    try:  # fall back to the process itself
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK") * 1e6
    except (OSError, IndexError, ValueError):
        return None


def _mem_gb(pid: int) -> float | None:
    d = _cgroup_dir(pid)
    if d is not None and d.name.startswith("mdbench-job"):
        try:
            return int((d / "memory.current").read_text()) / GIB
        except OSError:
            pass
    try:
        for ln in Path(f"/proc/{pid}/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) * 1024 / GIB
    except OSError:
        pass
    return None


def _gpu_now() -> str:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        util, used, temp = (x.strip() for x in out.split(","))
        return f"GPU util {util}% · VRAM used {float(used) / 1024:.1f} GB · {temp} °C"
    except (OSError, subprocess.SubprocessError, ValueError):
        return "GPU n/a"


def render_job(con: sqlite3.Connection, j: sqlite3.Row, cpu_pct: float | None) -> list[str]:
    """The watch block of one job."""
    req = Request.from_json(j["request"])
    prog = progress.read(j["rundir"])
    st = read_status(j["rundir"])
    s = db.open_session(con, j["id"]) if j["state"] == "running" else None
    alloc = json.loads(s["alloc"]) if s else {}
    out = []
    res = (
        (
            f"cpus {alloc.get('cpus', req.cpus)} · GPU {alloc.get('gpu_pct', req.gpu)}% · "
            f"mem cap {alloc.get('mem_gb', 0):.1f} GB"
        )
        if alloc
        else _short_req(req)
    )
    mem = _mem_gb(int(s["pid"])) if s and s["pid"] else None
    if mem is not None:
        res += f" (using {mem:.1f})"
    if cpu_pct is not None:
        res += f" · CPU {cpu_pct:.0f}%"
    out.append(f"JOB {j['id']}  {j['name']}  {j['state'].upper()}  {res}")
    overall = 1.0 if j["state"] == "done" else float(prog.get("overall") or 0.0)
    left, src = _eta(con, j, prog)
    eta_txt = (
        ""
        if left is None
        else (
            f"ETA {time.strftime('%a %H:%M', time.localtime(time.time() + left * 60))} "
            f"({_fmt_min(left)} left, {'measured now' if src == 'now' else src})"
        )
    )
    unit, done, total = prog.get("unit"), prog.get("done"), prog.get("total")
    n_st = int(prog.get("n_stages") or 1)
    if n_st == 1 and total:
        work = (
            f"{float(done):.4g} / {float(total):.4g} {unit}"
            if unit == "ns"
            else f"{int(done)} / {int(total)} {unit}"
        )
    else:
        work = ""
    out.append(f"  overall    {_bar(overall)} {overall:6.1%}  {work:24} {eta_txt}")
    if n_st > 1:
        frac = float(done or 0) / float(total) if total else 0.0
        stage_work = f"{float(done or 0):.4g} / {float(total):.4g} {unit}" if total else ""
        out.append(
            f"  stage      {_bar(frac)} {frac:6.1%}  {prog.get('stage') or ''} "
            f"({int(prog.get('stage_index', 0)) + 1} of {n_st}) {stage_work}"
        )
    chk = prog.get("checkpoint")
    phase = prog.get("phase", "?")
    if chk is not None and done is not None and total:
        risk = float(done) - float(chk)
        r = _rate(prog)
        risk_t = ""
        if r and total:
            per_unit_s = 1.0 / (r * n_st * float(total))
            risk_t = f" ≈ {_fmt_min(risk * per_unit_s / 60)}"
        out.append(
            f"  checkpoint last safe point {float(chk):.4g} {unit} · lost on a crash: "
            f"{risk:.4g} {unit}{risk_t} · a stop you request loses nothing"
        )
    elif phase == "setup":
        out.append("  checkpoint set-up phase (minimise/equilibrate): not interruptible, minutes")
    if s:
        sess_m = (time.time() - float(s["started_unix"])) / 60
        lim = "none" if s["limit_min"] is None else _fmt_min(float(s["limit_min"]))
        cum = float(st.get("elapsed_s") or 0) / 60 + (sess_m if st.get("state") == "running" else 0)
        out.append(
            f"  session    #{st.get('sessions', '?')} · phase {phase} · this session "
            f"{_fmt_min(sess_m)} of limit {lim} · cumulative {_fmt_min(cum)}"
        )
        r = _rate(prog)
        if r and n_st == 1 and unit == "ns" and total:
            out.append(f"  throughput {r * float(total) * 86400:.0f} ns/day (this session)")
        elif r:
            out.append(f"  throughput {r * 360000:.2f} %/h (this session)")
    if j["reason"]:
        out.append(f"  note       {j['reason']}")
    return out


def cmd_watch(a: argparse.Namespace) -> int:
    con = db.connect()
    prev: dict[int, tuple[float, float]] = {}
    try:
        while True:
            ids = (
                [int(x) for x in a.jobs]
                if a.jobs
                else [j["id"] for j in db.jobs(con, ("running",))]
            )
            blocks: list[str] = []
            now = time.monotonic()
            for jid in ids:
                j = db.job(con, jid)
                s = db.open_session(con, jid) if j["state"] == "running" else None
                cpu_pct = None
                if s and s["pid"]:
                    u = _cpu_usec(int(s["pid"]))
                    if u is not None:
                        if jid in prev and now > prev[jid][0]:
                            cpu_pct = (u - prev[jid][1]) / 1e4 / (now - prev[jid][0])
                        prev[jid] = (now, u)
                blocks += [*render_job(con, j, cpu_pct), ""]
            pid = daemon_pid()
            head = (
                f"mdbench watch · {time.strftime('%H:%M:%S')} · scheduler "
                f"{'pid ' + str(pid) if pid else 'STOPPED'} · power {_power()} · {_gpu_now()}"
            )
            if not ids:
                blocks = ["no running jobs (mdbench queue shows the rest)"]
            text = "\n".join([head, "", *blocks])
            if a.once:
                print(text)
                return 0
            sys.stdout.write("\x1b[H\x1b[2J" + text + "\n(Ctrl-C leaves; jobs keep running)\n")
            sys.stdout.flush()
            time.sleep(a.interval)
    except KeyboardInterrupt:
        print()
        return 0


def _set_control(jid: int, what: str) -> int:
    con = db.connect()
    j = db.job(con, jid)
    if j["state"] in db.FINAL:
        print(f"job {jid} is already {j['state']}")
        return 1
    if j["state"] == "running" and daemon_pid() is None:
        print(
            f"job {jid} is marked running but the scheduler is not; `mdbench sched start` "
            "first (it re-adopts or re-queues it)",
            file=sys.stderr,
        )
        return 1
    with db.tx(con):
        if j["state"] == "running":
            db.set_job(con, jid, control=what)
        elif what == "cancel":
            db.set_job(con, jid, state="cancelled", reason="cancelled by you", control=None)
        else:
            db.set_job(con, jid, state="paused", reason="stopped by you", control=None)
    if j["state"] == "running":
        print(
            f"job {jid}: {what} requested; it pauses at its next restart point "
            "(MD: under a minute; ABFE: within 5 iterations)"
        )
    else:
        print(f"job {jid}: {'cancelled' if what == 'cancel' else 'paused'}")
    return 0


def cmd_stop(a: argparse.Namespace) -> int:
    con = db.connect()
    ids = (
        [j["id"] for j in db.jobs(con, ("running", "pending"))] if a.job == "all" else [int(a.job)]
    )
    rc = 0
    for jid in ids:
        rc |= _set_control(jid, "stop")
    return rc


def cmd_cancel(a: argparse.Namespace) -> int:
    return _set_control(int(a.job), "cancel")


def cmd_resume(a: argparse.Namespace) -> int:
    con = db.connect()
    j = db.job(con, int(a.job))
    if j["state"] not in ("paused", "failed", "held", "pending", "cancelled"):
        print(f"job {j['id']} is {j['state']}; only paused/failed/held/cancelled jobs resume")
        return 1
    old = json.loads(j["request"])
    if a.mem is not None:
        old["mem_leave_gb"] = None
    if a.mem_leave is not None:
        old["mem_gb"] = None
    req = build_request(
        None, **{**old, **{k: v for k, v in _overrides(a).items() if v is not None}}
    )
    if a.time is not None or a.no_time:
        req.time_limit_min = None if a.no_time else a.time
    if a.preset:
        req = build_request(
            a.preset,
            time_limit_min=req.time_limit_min,
            **{k: v for k, v in _overrides(a).items() if v is not None},
        )
    req.validate()
    if req.time_limit_min is not None and not j["pausable"]:
        print("refused: this runner cannot pause; drop --time", file=sys.stderr)
        return 2
    with db.tx(con):
        db.set_job(
            con,
            j["id"],
            state="pending",
            request=req.to_json(),
            reason="",
            control=None,
            interrupts=0,
            priority=int(a.priority) if a.priority is not None else j["priority"],
        )
    print(f"job {j['id']}: queued again · {req.describe()}")
    if a.start:
        _ensure_daemon(quiet=False)
    elif daemon_pid() is None:
        print("  scheduler  not running: `mdbench sched start`")
    return 0


def cmd_hold(a: argparse.Namespace) -> int:
    con = db.connect()
    j = db.job(con, int(a.job))
    if j["state"] != "pending":
        print(f"job {j['id']} is {j['state']}; only pending jobs can be held")
        return 1
    db.set_job(con, j["id"], state="held", reason="held by you")
    print(f"job {j['id']}: held")
    return 0


def cmd_release(a: argparse.Namespace) -> int:
    con = db.connect()
    j = db.job(con, int(a.job))
    if j["state"] != "held":
        print(f"job {j['id']} is {j['state']}, not held")
        return 1
    db.set_job(con, j["id"], state="pending", reason="")
    print(f"job {j['id']}: released")
    return 0


def cmd_acct(a: argparse.Namespace) -> int:
    con = db.connect()
    rows = db.sessions(con, int(a.job) if a.job else None)
    print(
        f"{'SESS':>4} {'JOB':>3}  {'STARTED (UTC)':20} {'TIME':>9}  {'PROGRESS':>15}  "
        f"{'OUTCOME':11} {'ALLOC':44} NOTE"
    )
    for s in rows:
        al = json.loads(s["alloc"])
        alloc = (
            f"cpus {al.get('cpus')} ({al.get('n_threads')}t) gpu {al.get('gpu_pct')}% "
            f"mem {al.get('mem_gb')}G"
        )
        secs = s["seconds"] if s["seconds"] is not None else time.time() - s["started_unix"]
        p0, p1 = s["overall_start"] or 0.0, s["overall_end"]
        prog = f"{p0:.1%}->{p1:.1%}" if p1 is not None else f"{p0:.1%}->…"
        print(
            f"{s['id']:>4} {s['job_id']:>3}  {s['started_utc'][:19]:20} "
            f"{_fmt_min(secs / 60):>9}  {prog:>15}  {(s['outcome'] or 'running'):11} "
            f"{alloc[:44]:44} {s['note'] or ''}"
        )
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    con = db.connect()
    jobs = db.jobs(con, ("pending", "paused") if a.include_paused else ("pending",))
    lanes = {"GPU": [], "CPU": []}
    for j in jobs:
        req = Request.from_json(j["request"])
        lanes["GPU" if req.gpu > 0 else "CPU"].append(j)
    print(f"plan for {_fmt_min(a.minutes)} (knapsack DP, finishing a job is worth 60 min extra)")
    for lane, js in lanes.items():
        if not js:
            continue
        items, ests = [], {}
        for j in js:
            req = Request.from_json(j["request"])
            e = estimate(con, j)
            ests[j["id"]] = e
            items.append(
                Item(
                    j["id"],
                    int(j["priority"]),
                    e.remaining_min,
                    req.min_slice_min,
                    bool(j["pausable"]),
                )
            )
        choice = plan(items, a.minutes)
        print(f"  {lane} lane:")
        used = 0.0
        for c in choice:
            j = db.job(con, c.job_id)
            used += c.minutes
            what = "finish" if c.finishes else "partial, pauses at the end"
            print(
                f"    job {c.job_id:>3} {j['name'][:30]:30} {_fmt_min(c.minutes):>10}  {what} "
                f"(estimate: {ests[c.job_id].source})"
            )
        skipped = [j for j in js if j["id"] not in {c.job_id for c in choice}]
        for j in skipped:
            e = ests[j["id"]]
            print(
                f"    job {j['id']:>3} {j['name'][:30]:30} {'—':>10}  not this time "
                f"(needs {_fmt_min(e.remaining_min)}, {e.source})"
            )
        print(f"    uses {_fmt_min(used)} of {_fmt_min(a.minutes)}")
    return 0


def cmd_sched(a: argparse.Namespace) -> int:
    if a.action == "start":
        until = None
        if a.until:
            hh, mm = (int(x) for x in a.until.split(":"))
            t = datetime.now().replace(hour=hh, minute=mm, second=0, microsecond=0)
            until = t.timestamp() if t.timestamp() > time.time() else t.timestamp() + 86400
        if a.foreground:
            from mdbench.sched.daemon import Daemon

            return Daemon(a.minutes, until, a.exit_when_idle, a.poll).run()
        extra = []
        if a.minutes:
            extra += ["--minutes", str(a.minutes)]
        if a.until:
            extra += ["--until", a.until]
        if a.exit_when_idle:
            extra += ["--exit-when-idle"]
        if daemon_pid():
            print(f"scheduler already running (pid {daemon_pid()})")
            return 0
        return 0 if _ensure_daemon(quiet=False, extra=extra) else 1
    if a.action == "stop":
        pid = daemon_pid()
        if not pid:
            print("scheduler is not running")
            return 0
        os.kill(pid, signal.SIGTERM)
        print(f"scheduler (pid {pid}): pausing running jobs, then stopping")
        if a.no_wait:
            return 0
        t0 = time.time()
        while pid_alive(pid):
            time.sleep(1)
            if time.time() - t0 > a.timeout:
                print(
                    f"still stopping after {a.timeout:.0f} s (ABFE set-up cannot be "
                    "interrupted); it will exit by itself",
                    file=sys.stderr,
                )
                return 1
        print(f"stopped after {time.time() - t0:.0f} s")
        return 0
    pid = daemon_pid()
    print(f"scheduler: {'running, pid ' + str(pid) if pid else 'stopped'}")
    print(f"state dir: {db.sched_dir()}")
    return 0


def cmd_resources(_a: argparse.Namespace) -> int:
    topo = cpu_topology()
    p = [c for c in topo if c.perf]
    e = [c for c in topo if not c.perf]
    print(
        f"CPU   {len(p)} P-cores: threads {format_cpu_list(t for c in p for t in c.threads)}"
        f" (2 per core)"
    )
    if e:
        print(f"      {len(e)} E-cores: threads {format_cpu_list(t for c in e for t in c.threads)}")
    print(f"RAM   {mem_total_bytes() / GIB:.1f} GB total; the last 1 GB is never handed out")
    print(f"GPU   {_gpu_now()}; budget 5 GB VRAM; shares below 100% use NVIDIA MPS")
    print(f"power {_power()}")
    con = db.connect()
    running = db.jobs(con, ("running",))
    for j in running:
        s = db.open_session(con, j["id"])
        if s:
            print(f"in use by job {j['id']}: {s['alloc']}")
    print("\npresets:")
    for k, _v in PRESETS.items():
        print(f"  {k:11} {build_request(k).describe()}")
    print(
        "\n--cpus examples: 4c8t (4 P-cores, 8 threads) · 8t (8 threads, E-cores first) · "
        "6e · 2p · all · 0-7"
    )
    return 0


# ------------------------------------------------------------------------- wiring


def add_parsers(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    s = sub.add_parser("submit", help="queue a config as a job with a resource request")
    s.add_argument("config")
    _add_resource_args(s, True)
    s.add_argument("--priority", type=int, default=0, help="higher runs first; +1 = double value")
    s.add_argument("--after", help="job ids that must be done first, e.g. 3,4")
    s.add_argument("--est", type=parse_minutes, help="your estimate of the total run time")
    s.add_argument("--env", help="micromamba env (default: from the config)")
    s.add_argument("--name")
    s.add_argument("--hold", action="store_true", help="queue it held")
    s.add_argument("--start", action="store_true", help="start the scheduler if it is not running")
    s.add_argument(
        "--split",
        action="store_true",
        help="one job per part (ABFE leg, umbrella window) plus a combine job; resources are "
        "per part, --est is the whole run (`mdbench parts CONFIG` lists the parts)",
    )

    q = sub.add_parser("queue", help="list jobs")
    q.add_argument("--all", action="store_true")

    w = sub.add_parser("watch", help="live progress of running jobs")
    w.add_argument("jobs", nargs="*")
    w.add_argument("--interval", type=float, default=5.0)
    w.add_argument("--once", action="store_true")

    st = sub.add_parser("stop", help="pause a job (or `all`) at its next restart point")
    st.add_argument("job")
    c = sub.add_parser("cancel", help="stop a job for good (its run dir is kept)")
    c.add_argument("job")
    r = sub.add_parser("resume", help="queue a paused/failed/held job again")
    r.add_argument("job")
    _add_resource_args(r, False)
    r.add_argument("--no-time", action="store_true", help="drop the time limit")
    r.add_argument("--priority", type=int)
    r.add_argument("--start", action="store_true")
    h = sub.add_parser("hold", help="keep a pending job from starting")
    h.add_argument("job")
    rl = sub.add_parser("release", help="undo hold")
    rl.add_argument("job")
    ac = sub.add_parser("acct", help="sessions: when, how long, with what, how they ended")
    ac.add_argument("job", nargs="?")
    pl = sub.add_parser("plan", help="what the DP would run in a time budget (runs nothing)")
    pl.add_argument("--minutes", type=parse_minutes, required=True)
    pl.add_argument("--include-paused", action="store_true")

    sc = sub.add_parser("sched", help="start/stop/status of the scheduler daemon")
    sc.add_argument("action", choices=("start", "stop", "status"))
    sc.add_argument("--minutes", type=parse_minutes, help="session budget (start)")
    sc.add_argument("--until", help="session ends at HH:MM (start)")
    sc.add_argument("--exit-when-idle", action="store_true")
    sc.add_argument("--foreground", action="store_true", help="run in this terminal")
    sc.add_argument("--poll", type=float, default=5.0, help=argparse.SUPPRESS)
    sc.add_argument("--no-wait", action="store_true", help="stop: do not wait for the pause")
    sc.add_argument("--timeout", type=float, default=3600.0, help=argparse.SUPPRESS)

    sub.add_parser("resources", help="this machine, the presets, what is in use")


COMMANDS = {
    "submit": cmd_submit,
    "queue": cmd_queue,
    "watch": cmd_watch,
    "stop": cmd_stop,
    "cancel": cmd_cancel,
    "resume": cmd_resume,
    "hold": cmd_hold,
    "release": cmd_release,
    "acct": cmd_acct,
    "plan": cmd_plan,
    "sched": cmd_sched,
    "resources": cmd_resources,
}

__all__ = ["COMMANDS", "add_parsers", "parse_minutes", "render_job"]
