"""The scheduler loop: ``mdbench sched start`` (``--foreground`` runs it in this terminal).

Every few seconds it:

1. **reaps** finished jobs and decides what their exit means, from what the run itself
   recorded (rows in ``results/``, ``status.json``), never from the exit code alone;
2. **acts on requests** from the CLI (``stop``, ``cancel``) by sending the job SIGTERM, which
   the engines turn into a clean pause at the next restart point;
3. **pauses on battery** the jobs that asked for it (``--on-battery pause``, the default);
4. **starts** waiting jobs whose dependencies are done and whose resources fit beside the
   running ones, highest priority first. With a session budget (``--minutes``/``--until``)
   the order and the set come from the knapsack plan, recomputed after each job ends.

A running job is never moved or resized: it keeps its allocation until it finishes, is
stopped, or reaches its time limit. Jobs run in their own session and survive a crash of
the daemon; a restarted daemon adopts them. A job found dead without having paused (power
cut, kill -9) is re-queued and resumes from its last checkpoint, at most three times in a
row without progress.

Stopping the daemon (``mdbench sched stop``, SIGTERM, Ctrl-C) pauses every running job,
re-queues it, and exits once they have all written their restart points.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import sqlite3
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mdbench import REPO_ROOT, parts, progress
from mdbench.sched import db
from mdbench.sched.planner import Item, estimate, plan
from mdbench.sched.resources import (
    Allocation,
    Request,
    allocate,
    child_env,
    gpu_free_vram_gb,
    launch_prefix,
    on_ac_power,
    preexec,
    systemd_scope_available,
)

MAX_INTERRUPTS = 3
EXIT_PAUSED = 75
EXIT_BUSY = 76


@dataclass
class Child:
    job_id: int
    session_id: int
    pid: int
    alloc: Allocation
    popen: subprocess.Popen[bytes] | None  # None when adopted after a daemon restart
    unit: str
    limit_by: str | None
    signalled: bool = False
    why: str = ""  # battery | drain | control
    started: float = field(default_factory=time.monotonic)


def _say(msg: str) -> None:
    print(f"[sched {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def pid_alive(pid: int) -> bool:
    """True if ``pid`` exists and is not a zombie."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def is_done(job: sqlite3.Row) -> bool:
    """True when ``results/<branch>.parquet`` holds a row with this job's ``config_hash``."""
    from mdbench.schema import read_results

    try:
        table = read_results(job["branch"])
    except Exception:
        return False
    if "config_hash" not in table.column_names:
        return False
    return job["chash"] in set(table.column("config_hash").to_pylist())


def read_status(rundir: str | Path) -> dict[str, Any]:
    try:
        return json.loads((Path(rundir) / "status.json").read_text())
    except (OSError, ValueError):
        return {}


def oom_killed(unit: str) -> bool:
    """True if systemd logged an OOM kill for this job's scope."""
    try:
        out = subprocess.run(
            ["journalctl", "--user", "-u", f"{unit}.scope", "-n", "50", "-o", "cat", "--no-pager"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "oom" in out.lower()


def log_tail(path: Path, n: int = 3) -> str:
    try:
        lines = [ln for ln in path.read_text(errors="replace").splitlines() if ln.strip()]
    except OSError:
        return ""
    return " | ".join(lines[-n:])[-300:]


class Daemon:
    """One scheduler process. Holds ``runs/sched/daemon.lock`` while alive."""

    def __init__(
        self,
        minutes: float | None = None,
        until_unix: float | None = None,
        exit_when_idle: bool = False,
        poll_s: float = 5.0,
    ) -> None:
        self.dir = db.sched_dir()
        self.logs = self.dir / "logs"
        self.logs.mkdir(exist_ok=True)
        self.con = db.connect()
        self.deadline: float | None = None  # unix time
        if minutes is not None:
            self.deadline = time.time() + float(minutes) * 60.0
        if until_unix is not None:
            self.deadline = min(self.deadline or until_unix, until_unix)
        self.exit_when_idle = exit_when_idle
        self.poll_s = poll_s
        self.children: dict[int, Child] = {}
        self.draining = False
        self.mps_dir = self.dir / "mps"
        self.mps_started = False
        self.env_cache: dict[str, dict[str, str]] = {}
        self.use_scope = systemd_scope_available()
        self._locks: list[Any] = []
        self._last_reason: dict[int, str] = {}

    # ------------------------------------------------------------------ lifecycle
    def acquire(self) -> bool:
        """Take the daemon lock (and the legacy nightly lock, so the two never overlap)."""
        paths = [self.dir / "daemon.lock"]
        if "MDBENCH_SCHED_DIR" not in os.environ:  # the real queue; isolated tests skip it
            paths.append(REPO_ROOT / "runs" / ".nightly.lock")
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            fh = path.open("w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                _say(f"{path} is held by another scheduler or nightly session; exiting")
                return False
            self._locks.append(fh)
        (self.dir / "daemon.pid").write_text(str(os.getpid()))
        return True

    def release(self) -> None:
        try:
            if (self.dir / "daemon.pid").read_text().strip() == str(os.getpid()):
                (self.dir / "daemon.pid").unlink()
        except OSError:
            pass
        for fh in self._locks:
            fh.close()

    def run(self) -> int:
        if not self.acquire():
            return 3
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        until = (
            "none"
            if self.deadline is None
            else time.strftime("%H:%M", time.localtime(self.deadline))
        )
        _say(
            f"start pid {os.getpid()} · session deadline {until} · memory scopes "
            f"{'on' if self.use_scope else 'OFF (no systemd user session)'}"
        )
        try:
            self.recover()
            while True:
                self.reap()
                self.controls()
                self.battery()
                started = 0 if self.draining else self.start_jobs()
                if not self.children:
                    if self.draining:
                        _say("all jobs paused; scheduler stopped")
                        break
                    if self.deadline is not None and time.time() >= self.deadline:
                        _say("session budget used; scheduler stopped")
                        break
                    if self.exit_when_idle and started == 0 and not self._waiting_on_battery():
                        _say("nothing left that can start; scheduler stopped")
                        break
                if self.mps_started and not any(c.alloc.mps for c in self.children.values()):
                    self.stop_mps()
                time.sleep(self.poll_s)
        finally:
            if self.mps_started:
                self.stop_mps()
            self.release()
        return 0

    def _on_signal(self, signum: int, _frame: Any) -> None:
        if not self.draining:
            _say(f"signal {signum}: pausing running jobs, then stopping")
        self.draining = True
        for c in self.children.values():
            self._term(c, "drain")

    # ------------------------------------------------------------------ recovery
    def recover(self) -> None:
        """Adopt live jobs from a previous daemon; re-queue the ones that died with it."""
        for j in db.jobs(self.con, ("running",)):
            s = db.open_session(self.con, j["id"])
            pid = int(s["pid"]) if s and s["pid"] else None
            if s and pid and pid_alive(pid) and self._is_our_run(pid, j):
                alloc = Allocation(**_alloc_from_summary(json.loads(s["alloc"])))
                self.children[j["id"]] = Child(
                    j["id"], s["id"], pid, alloc, None, s["unit"] or "", s["limit_by"]
                )
                _say(f"job {j['id']}: adopted running pid {pid}")
                if alloc.mps:
                    self.mps_started = True  # its MPS daemon outlived the old scheduler
                continue
            child = Child(
                j["id"],
                s["id"] if s else 0,
                pid or 0,
                Allocation([], 0, 0, 0, 0),
                None,
                s["unit"] if s else "",
                s["limit_by"] if s else None,
            )
            self.finish(child, None)

    @staticmethod
    def _is_our_run(pid: int, j: sqlite3.Row) -> bool:
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            return False
        return b"mdbench" in b" ".join(cmd) and j["config"].encode() in cmd

    # ------------------------------------------------------------------ reaping
    def reap(self) -> None:
        for jid, c in list(self.children.items()):
            if c.popen is not None:
                rc = c.popen.poll()
                if rc is None:
                    continue
            else:
                if pid_alive(c.pid):
                    continue
                rc = None
            del self.children[jid]
            self.finish(c, rc)

    def finish(self, c: Child, rc: int | None) -> None:
        """Record how a session ended and move the job to its next state."""
        j = db.job(self.con, c.job_id)
        st = read_status(j["rundir"])
        prog = progress.read(j["rundir"])
        overall = float(prog.get("overall") or 0.0)
        s = self.con.execute("SELECT * FROM sessions WHERE id=?", (c.session_id,)).fetchone()
        started = float(s["started_unix"]) if s else time.time()
        progressed = s is not None and overall > float(s["overall_start"] or 0.0) + 1e-4
        state = st.get("state")
        interrupts = 0 if progressed else int(j["interrupts"])
        logf = self.logs / f"job-{j['id']}.log"

        if rc == EXIT_BUSY and not is_done(j):  # status.json belongs to the other process
            if j["control"] == "cancel":
                outcome, new, reason = "cancelled", "cancelled", "cancelled by you"
            else:
                outcome, new = "refused", "paused"
                reason = "already running outside this job; resume it when that run has ended"
        elif is_done(j) or state == "done":
            outcome, new, reason = "done", "done", ""
        elif j["control"] == "cancel":
            outcome, new, reason = "cancelled", "cancelled", "cancelled by you"
        elif state == "paused":
            if j["control"] == "stop":
                outcome, new, reason = "paused", "paused", "stopped by you"
            elif c.why == "battery":
                outcome, new, reason = "requeued", "pending", "on battery: continues on mains"
            elif c.why == "drain" or self.draining:
                outcome, new, reason = (
                    "requeued",
                    "pending",
                    "scheduler stopped: continues on next start",
                )
            elif c.limit_by == "job":
                lim = f"{s['limit_min']:.0f} min" if s and s["limit_min"] else "its limit"
                outcome, new, reason = "paused", "paused", f"time limit reached ({lim})"
            else:
                outcome, new, reason = "requeued", "pending", "session budget used"
        elif rc is not None and rc in (-9, 137) and c.unit and oom_killed(c.unit):
            cap = c.alloc.mem_gb
            outcome, new = "failed", "failed"
            reason = f"killed: memory cap {cap:.1f} GB reached (resume with a larger --mem)"
        elif state == "running" or rc is None or rc in (-9, 137):
            interrupts += 1
            outcome = "interrupted"
            if interrupts >= MAX_INTERRUPTS:
                new, reason = "failed", f"died {interrupts} times without progress; see {logf}"
            else:
                new, reason = "pending", "interrupted (crash/kill/power): resumes from checkpoint"
        else:
            outcome, new = "failed", "failed"
            reason = f"exit {rc}: {st.get('note') or log_tail(logf)}"[:300]

        if s is not None:
            self.con.execute(
                "UPDATE sessions SET ended_utc=?, seconds=?, exit_code=?, outcome=?, "
                "overall_end=?, note=? WHERE id=?",
                (
                    db.now_utc(),
                    round(time.time() - started, 1),
                    rc,
                    outcome,
                    overall,
                    reason,
                    c.session_id,
                ),
            )
        db.set_job(self.con, j["id"], state=new, control=None, reason=reason, interrupts=interrupts)
        _say(
            f"job {j['id']} {j['name']}: {outcome} -> {new}"
            f"{' (' + reason + ')' if reason else ''} at {overall:.1%}"
        )

    # ------------------------------------------------------------------ requests
    def controls(self) -> None:
        for j in self.con.execute("SELECT * FROM jobs WHERE control IS NOT NULL"):
            c = self.children.get(j["id"])
            if c is not None:
                self._term(c, "control")
            elif j["state"] in ("pending", "held", "paused"):
                if j["control"] == "cancel":
                    db.set_job(
                        self.con,
                        j["id"],
                        state="cancelled",
                        control=None,
                        reason="cancelled by you",
                    )
                else:
                    db.set_job(
                        self.con, j["id"], state="paused", control=None, reason="stopped by you"
                    )
            elif j["state"] in db.FINAL:
                db.set_job(self.con, j["id"], control=None)

    def _term(self, c: Child, why: str) -> None:
        if c.signalled:
            return
        c.signalled, c.why = True, why
        try:
            os.kill(c.pid, signal.SIGTERM)
            _say(f"job {c.job_id}: SIGTERM ({why}); it pauses at its next restart point")
        except ProcessLookupError:
            pass

    def battery(self) -> None:
        if on_ac_power() is not False:
            return
        for c in self.children.values():
            req = Request.from_json(db.job(self.con, c.job_id)["request"])
            if req.on_battery == "pause":
                self._term(c, "battery")

    def _waiting_on_battery(self) -> bool:
        if on_ac_power() is not False:
            return False
        return any(
            Request.from_json(j["request"]).on_battery == "pause"
            for j in db.jobs(self.con, ("pending",))
        )

    # ------------------------------------------------------------------ starting
    def _set_reason(self, jid: int, reason: str) -> None:
        if self._last_reason.get(jid) != reason:
            self._last_reason[jid] = reason
            db.set_job(self.con, jid, reason=reason)

    def candidates(self) -> list[tuple[sqlite3.Row, float | None, str | None]]:
        """Startable jobs in order, each with the time it may use and which limit binds."""
        out = []
        on_batt = on_ac_power() is False
        ready = []
        for j in db.jobs(self.con, ("pending",)):
            if j["control"]:
                continue
            dep_states = [db.job(self.con, d)["state"] for d in db.deps(j)]
            bad = [s for s in dep_states if s in ("failed", "cancelled")]
            if bad:
                db.set_job(
                    self.con, j["id"], state="held", reason="a dependency failed or was cancelled"
                )
                continue
            if any(s != "done" for s in dep_states):
                self._set_reason(j["id"], f"waiting for job(s) {j['after']}")
                continue
            req = Request.from_json(j["request"])
            if on_batt and req.on_battery == "pause":
                self._set_reason(j["id"], "on battery: waits for mains")
                continue
            ready.append(j)

        sess_left = None if self.deadline is None else (self.deadline - time.time()) / 60.0
        if sess_left is not None and sess_left <= 0.05:
            return []  # the session is over: start nothing, keep the reasons jobs ended with
        if sess_left is not None:
            ordered = self._planned(ready, sess_left)
        else:
            ordered = sorted(ready, key=lambda j: (-int(j["priority"]), int(j["id"])))
            ordered = [(j, None) for j in ordered]
        for j, _planned_min in ordered:
            req = Request.from_json(j["request"])
            limits = {"job": req.time_limit_min, "session": sess_left}
            limits = {k: v for k, v in limits.items() if v is not None}
            limit_by = min(limits, key=limits.get) if limits else None
            limit = limits[limit_by] if limit_by else None
            # The minimum slice guards session budgets; a job's own --time is your choice.
            if limit_by == "session" and limit is not None and limit < req.min_slice_min:
                self._set_reason(
                    j["id"],
                    f"only {limit:.0f} min left, below its {req.min_slice_min:g} min minimum slice",
                )
                continue
            if limit is not None and not j["pausable"]:
                est = estimate(self.con, j)
                if est.remaining_min is None or est.remaining_min > limit:
                    self._set_reason(j["id"], "cannot pause and may not finish in the time left")
                    continue
                limit, limit_by = None, None
            out.append((j, limit, limit_by))
        return out

    def _planned(
        self, ready: list[sqlite3.Row], left_min: float
    ) -> list[tuple[sqlite3.Row, float]]:
        """Knapsack plan per lane (GPU jobs, CPU-only jobs) for the minutes left."""
        by_id = {j["id"]: j for j in ready}
        out: list[tuple[sqlite3.Row, float]] = []
        for lane_gpu in (True, False):
            lane = [j for j in ready if (Request.from_json(j["request"]).gpu > 0) == lane_gpu]
            items = []
            for j in lane:
                req = Request.from_json(j["request"])
                est = estimate(self.con, j)
                items.append(
                    Item(
                        j["id"],
                        int(j["priority"]),
                        est.remaining_min,
                        req.min_slice_min,
                        bool(j["pausable"]),
                    )
                )
            choices = plan(items, left_min)
            out.extend((by_id[ch.job_id], ch.minutes) for ch in choices)
            chosen = {ch.job_id for ch in choices}
            for j in lane:
                if j["id"] not in chosen:
                    self._set_reason(j["id"], "not in tonight's plan (does not fit the budget)")
        return out

    def start_jobs(self) -> int:
        started = 0
        for j, limit, limit_by in self.candidates():
            req = Request.from_json(j["request"])
            running = [c.alloc for c in self.children.values()]
            free = gpu_free_vram_gb() if req.gpu > 0 and not any(a.gpu for a in running) else None
            alloc, why = allocate(req, running, free_vram_gb=free)
            if alloc is None:
                self._set_reason(j["id"], f"waiting: {why}")
                continue
            try:
                self.launch(j, req, alloc, limit, limit_by)
                started += 1
            except Exception as err:  # a launch failure must not take the daemon down
                db.set_job(
                    self.con, j["id"], state="failed", reason=f"launch failed: {err!r}"[:300]
                )
                _say(f"job {j['id']}: launch failed: {err!r}")
        return started

    def launch(
        self,
        j: sqlite3.Row,
        req: Request,
        alloc: Allocation,
        limit: float | None,
        limit_by: str | None,
    ) -> None:
        from mdbench.nightly import activated_env

        if alloc.mps:
            self.ensure_mps()
        if j["env"] not in self.env_cache:
            self.env_cache[j["env"]] = activated_env(j["env"])
        base = dict(self.env_cache[j["env"]], PYTHONPATH=str(REPO_ROOT / "src"))
        for k in ("MDBENCH_RESULTS_DIR", "MDBENCH_SCHED_DIR"):
            if k in os.environ:
                base[k] = os.environ[k]
        env = child_env(alloc, base, self.mps_dir if alloc.mps else None)
        py = self.env_cache[j["env"]].get("CONDA_PREFIX") or str(
            Path.home() / "micromamba" / "envs" / j["env"]
        )
        n_sess = len(db.sessions(self.con, j["id"])) + 1
        # Job ids restart in every queue (tests, a recreated sched.db), and systemd refuses a
        # scope name that is in use, so the name also says which daemon started it and when.
        unit = f"mdbench-job{j['id']}-s{n_sess}-{os.getpid():x}-{int(time.time()):x}"
        alloc.scope = self.use_scope
        cmd = launch_prefix(alloc, unit, self.use_scope)
        cmd += [f"{py}/bin/python", "-m", "mdbench", "run", j["config"]]
        if j["part"]:
            cmd += ["--combine"] if j["part"] == parts.COMBINE else ["--part", j["part"]]
        if limit is not None:
            cmd += ["--minutes", f"{limit:.2f}"]
        if req.grace_min:
            cmd += ["--grace-minutes", f"{req.grace_min:g}"]
        logf = (self.logs / f"job-{j['id']}.log").open("ab")
        head = (
            f"\n===== job {j['id']} session {n_sess} {db.now_utc()} "
            f"{json.dumps(alloc.summary())} limit={limit} =====\n"
        )
        logf.write(head.encode())
        logf.flush()
        p = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            preexec_fn=preexec(alloc),
        )
        logf.close()
        overall0 = float(progress.read(j["rundir"]).get("overall") or 0.0)
        cur = self.con.execute(
            "INSERT INTO sessions (job_id, pid, unit, started_utc, started_unix, alloc, "
            "limit_min, limit_by, overall_start) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                j["id"],
                p.pid,
                unit,
                db.now_utc(),
                time.time(),
                json.dumps(alloc.summary()),
                limit,
                limit_by,
                overall0,
            ),
        )
        db.set_job(self.con, j["id"], state="running", reason="")
        self._last_reason.pop(j["id"], None)
        self.children[j["id"]] = Child(j["id"], int(cur.lastrowid), p.pid, alloc, p, unit, limit_by)
        lim = "no limit" if limit is None else f"{limit:.0f} min ({limit_by} limit)"
        _say(
            f"job {j['id']} {j['name']}: started pid {p.pid} · "
            f"{json.dumps(alloc.summary())} · {lim}"
        )

    # ------------------------------------------------------------------ MPS
    def _mps(self, command: str) -> subprocess.CompletedProcess[str]:
        env = dict(
            os.environ,
            CUDA_MPS_PIPE_DIRECTORY=str(self.mps_dir / "pipe"),
            CUDA_MPS_LOG_DIRECTORY=str(self.mps_dir / "log"),
        )
        return subprocess.run(
            ["nvidia-cuda-mps-control"],
            input=command,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    def ensure_mps(self) -> None:
        if self.mps_started:
            return
        for d in ("pipe", "log"):
            (self.mps_dir / d).mkdir(parents=True, exist_ok=True)
        env = dict(
            os.environ,
            CUDA_MPS_PIPE_DIRECTORY=str(self.mps_dir / "pipe"),
            CUDA_MPS_LOG_DIRECTORY=str(self.mps_dir / "log"),
        )
        if self._mps("get_server_list\n").returncode != 0:  # not running (or a stale socket)
            for stale in (self.mps_dir / "pipe").glob("*"):
                stale.unlink(missing_ok=True)
            subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True, timeout=20)
            time.sleep(0.5)
        self.mps_started = True
        _say("MPS daemon started (GPU shares below 100%)")

    def stop_mps(self) -> None:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            self._mps("quit\n")
        self.mps_started = False
        _say("MPS daemon stopped")


def _alloc_from_summary(s: dict[str, Any]) -> dict[str, Any]:
    from mdbench.sched.resources import parse_cpu_list

    return {
        "cpus": parse_cpu_list(str(s.get("cpus", ""))),
        "gpu": int(s.get("gpu_pct", 0)),
        "vram_gb": float(s.get("vram_gb", 0.0)),
        "mem_gb": float(s.get("mem_gb", 0.0)),
        "nice": int(s.get("nice", 0)),
        "mps": bool(s.get("mps", False)),
        "leave_gb": float(s.get("leave_gb", 0.0)),
    }


def daemon_pid() -> int | None:
    """PID of the running daemon, or None."""
    try:
        pid = int((db.sched_dir() / "daemon.pid").read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if pid_alive(pid) else None


__all__ = ["Daemon", "daemon_pid", "is_done", "pid_alive"]
