"""Scheduler: resource parsing and fitting, the knapsack plan, progress, and (slow) the daemon
end to end with the branch-z self-test job: stop/resume, time limit, kill -9 of the job and
of the scheduler, memory cap, failure, dependencies, concurrency."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import ClassVar

import pytest
import yaml

from mdbench import REPO_ROOT, progress
from mdbench.sched import resources as R
from mdbench.sched.planner import Item, plan

# The i7-13650HX: 6 hyper-threaded P-cores (0-11), 8 E-cores (12-19).
TOPO = tuple(R.Core(i, (2 * i, 2 * i + 1), True) for i in range(6)) + tuple(
    R.Core(6 + i, (12 + i,), False) for i in range(8)
)


# ---------------------------------------------------------------------------- resources


def test_cpu_list_round_trip():
    assert R.parse_cpu_list("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]
    assert R.format_cpu_list([11, 0, 1, 2, 3, 8, 10]) == "0-3,8,10-11"


@pytest.mark.parametrize(
    ("spec", "want"),
    [
        ("4c8t", [0, 1, 2, 3, 4, 5, 6, 7]),  # 4 P-cores, both threads
        ("4c4t", [0, 2, 4, 6]),  # one thread per P-core
        ("2c", [0, 1, 2, 3]),
        ("8t", list(range(12, 20))),  # threads: E-cores first
        ("10t", [*range(12, 20), 0, 1]),
        ("3e", [12, 13, 14]),
        ("2p", [0, 1, 2, 3]),
        ("all", list(range(20))),
        ("0-3", [0, 1, 2, 3]),
    ],
)
def test_pick_cpus(spec, want):
    assert R.pick_cpus(spec, set(), TOPO) == want


def test_pick_cpus_avoids_busy_and_refuses_impossible():
    assert R.pick_cpus("4c8t", {0, 1}, TOPO) == [2, 3, 4, 5, 6, 7, 8, 9]
    assert R.pick_cpus("4c8t", set(range(4)), TOPO) == [4, 5, 6, 7, 8, 9, 10, 11]
    assert R.pick_cpus("4c8t", set(range(6)), TOPO) is None  # only 3 whole P-cores left
    assert R.pick_cpus("all", {5}, TOPO) is None
    assert R.pick_cpus("7p", set(), TOPO) is None
    with pytest.raises(ValueError):
        R.pick_cpus("lots", set(), TOPO)


def test_build_request_presets_and_memory_modes():
    full = R.build_request("full")
    assert full.cpus == "all" and full.gpu == 100 and full.nice == 0 and full.vram() == 5.0
    r = R.build_request("full", cpus="4c8t", mem_gb=12.0)
    assert r.cpus == "4c8t" and r.mem_gb == 12.0 and r.mem_leave_gb is None
    r = R.build_request(None, mem_leave_gb=8.0, gpu=50)
    assert r.mem_gb is None and r.mem_leave_gb == 8.0 and r.vram() == 2.5
    assert R.build_request(None, gpu=0).vram() == 0.0
    assert json.loads(r.to_json())["gpu"] == 50
    assert R.Request.from_json(r.to_json()) == r


def test_allocate_shares_and_memory():
    total = 22.7
    a, why = R.allocate(R.build_request(None, cpus="4c8t", gpu=100, mem_leave_gb=8.0), [],
                        mem_total_gb=total, topo=TOPO)  # fmt: skip
    assert a is not None and a.cpus == list(range(8)) and not a.mps
    assert a.mem_gb == pytest.approx(total - 8.0)
    # the GPU is fully taken: a second GPU job waits, a CPU-only one fits beside it
    b, why = R.allocate(R.build_request(None, cpus="4e", gpu=50, mem_gb=2.0), [a],
                        mem_total_gb=total, topo=TOPO)  # fmt: skip
    assert b is None and "GPU" in why
    c, _ = R.allocate(R.build_request(None, cpus="4e", gpu=0, mem_gb=2.0), [a],
                      mem_total_gb=total, topo=TOPO)  # fmt: skip
    assert c is None  # the first job keeps 8 GB free for you: 14.7 used of 22.7 - 8
    c, why = R.allocate(R.build_request(None, cpus="4e", gpu=0, mem_gb=1.0), [a],
                        mem_total_gb=total + 1.0, topo=TOPO)  # fmt: skip
    assert c is not None and c.cpus == [12, 13, 14, 15] and c.gpu == 0
    # two half-GPU jobs share it through MPS
    h1, _ = R.allocate(R.build_request(None, cpus="2e", gpu=50, mem_gb=2.0), [],
                       mem_total_gb=total, topo=TOPO)  # fmt: skip
    h2, _ = R.allocate(R.build_request(None, cpus="2e", gpu=50, mem_gb=2.0), [h1],
                       mem_total_gb=total, topo=TOPO)  # fmt: skip
    assert h1.mps and h2.mps and not set(h1.cpus) & set(h2.cpus)


def test_child_env(tmp_path):
    a = R.Allocation(cpus=[12, 13], gpu=50, vram_gb=2.5, mem_gb=4.0, nice=10, mps=True)
    env = R.child_env(a, {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "7", "PATH": "/bin"}, tmp_path)
    assert env["OPENMM_CPU_THREADS"] == "2" and env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "50"
    assert env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] == "0=2560M"
    assert env["CUDA_MPS_PIPE_DIRECTORY"] == str(tmp_path / "pipe")
    assert json.loads(env["MDBENCH_ALLOC"])["cpus"] == "12-13"
    off = R.child_env(R.Allocation([0], 0, 0.0, 1.0, 0), {}, None)
    assert off["CUDA_VISIBLE_DEVICES"] == "" and "CUDA_MPS_PIPE_DIRECTORY" not in off
    full = R.child_env(R.Allocation([0], 100, 5.0, 1.0, 0), {}, None)
    assert "CUDA_VISIBLE_DEVICES" not in full and "CUDA_MPS_PIPE_DIRECTORY" not in full


def test_parse_minutes_and_sizes():
    from mdbench.sched.cli import parse_minutes

    assert parse_minutes("415") == 415 and parse_minutes("415m") == 415
    assert parse_minutes("6h") == 360 and parse_minutes("1h30m") == 90
    assert parse_minutes("none") is None
    assert R.parse_size_gb("8G") == 8 and R.parse_size_gb("512M") == 0.5


# ------------------------------------------------------------------------------ planner


def _ids(choices):
    return [(c.job_id, c.finishes) for c in choices]


def test_plan_prefers_finishing_and_puts_partial_last():
    items = [
        Item(1, 0, 300.0, 60.0, True),  # 5 h
        Item(2, 0, 120.0, 60.0, True),  # 2 h
        Item(3, 0, 90.0, 60.0, True),  # 1.5 h
    ]
    out = plan(items, 240.0)  # 4 h: finish 2 and 3 (3.5 h); 30 min left < 60 min slice
    assert sorted(_ids(out)) == [(2, True), (3, True)]
    out = plan(items, 480.0)  # 8 h: two jobs finish, a third fills the rest and goes last
    assert sum(c.finishes for c in out) == 2 and not out[-1].finishes
    assert sum(c.minutes for c in out) <= 480.0 + 1e-9
    assert sum(c.minutes for c in out) >= 480.0 - 5.0  # no idle time left on the table


def test_plan_priority_and_unknown_estimates():
    items = [Item(1, 0, 100.0, 60.0, True), Item(2, 3, None, 60.0, True)]
    out = plan(items, 200.0)
    # job 2 has priority 3 (8x value per minute) but an unknown length: it runs partially
    assert _ids(out) == [(2, False)] and out[0].minutes == pytest.approx(200.0)
    # a job that cannot pause and does not fit is never planned
    assert plan([Item(1, 0, 500.0, 60.0, False)], 240.0) == []
    assert plan([Item(1, 0, None, 60.0, False)], 240.0) == []
    assert plan([], 100.0) == [] and plan(items, 1.0) == []


def test_plan_matches_brute_force():
    import itertools
    import math
    import random

    rng = random.Random(1)
    for _ in range(40):
        items = [Item(i, rng.randint(-1, 2), rng.choice([None, rng.uniform(10, 300)]), 30.0,
                      rng.random() < 0.8) for i in range(rng.randint(1, 5))]  # fmt: skip
        budget = rng.uniform(30, 480)
        unit = 5.0

        def val(it, minutes, fin):
            w = 2.0**it.priority
            return w * (it.remaining_min + 60.0) if fin else w * minutes

        best = 0.0
        slots = int(budget // unit)
        for fin in itertools.product([0, 1], repeat=len(items)):
            fins = [it for it, f in zip(items, fin, strict=True) if f]
            if any(it.remaining_min is None for it in fins):
                continue
            used = sum(max(1, math.ceil(it.remaining_min / unit)) for it in fins)
            if used > slots:
                continue
            v = sum(val(it, 0, True) for it in fins)
            extra = 0.0
            for it in items:
                if it in fins or not it.pausable:
                    continue
                full = (
                    None if it.remaining_min is None else max(1, math.ceil(it.remaining_min / unit))
                )
                hi = slots - used if full is None else min(slots - used, full - 1)
                if hi >= math.ceil(it.min_slice_min / unit):
                    extra = max(extra, val(it, hi * unit, False))
            best = max(best, v + extra)
        got = plan(items, budget, unit_min=unit)
        gv = sum(val(next(i for i in items if i.job_id == c.job_id), c.minutes, c.finishes)
                 for c in got)  # fmt: skip
        assert gv == pytest.approx(best), (items, budget, got)


# ------------------------------------------------------------------------------ progress


def test_progress_stages_and_carry_over(tmp_path):
    progress.bind(tmp_path, session=1)
    progress.stage("window 1", 0, 4)
    progress.phase("production")
    progress.update(5, 10, "ns", checkpoint=4, force=True)
    d = progress.read(tmp_path)
    assert d["overall"] == pytest.approx(0.125) and d["checkpoint"] == 4 and d["unit"] == "ns"
    progress.stage("window 2", 1, 4)
    progress.update(10, 10, "ns", force=True)
    progress.unbind()
    assert progress.read(tmp_path)["overall"] == pytest.approx(0.5)
    progress.bind(tmp_path, session=2)  # a resumed session starts from where it was
    assert progress.read(tmp_path)["overall"] == pytest.approx(0.5)
    progress.unbind()
    progress.update(1, 2, "ns")  # unbound: no-op
    assert not progress.bound()


# ------------------------------------------------------------- end to end (slow, real daemon)

PY = sys.executable


def _chain(n: int, replicate: int | str) -> float:
    state = hashlib.sha256(str(replicate).encode()).hexdigest()
    for step in range(n):
        state = hashlib.sha256(f"{state}:{step}".encode()).hexdigest()
    return float(int(state[:8], 16) % 1_000_000)


@pytest.fixture
def sched(tmp_path, monkeypatch):
    """An isolated scheduler: its own state dir, results dir and run root."""
    env = dict(os.environ, MDBENCH_SCHED_DIR=str(tmp_path / "sched"),
               MDBENCH_RESULTS_DIR=str(tmp_path / "results"),
               PYTHONPATH=str(REPO_ROOT / "src"))  # fmt: skip
    for k, v in env.items():
        if k.startswith("MDBENCH_"):
            monkeypatch.setenv(k, v)

    class S:
        root = tmp_path
        procs: ClassVar[list[subprocess.Popen[bytes]]] = []

        def cli(self, *args: str, check: bool = True) -> str:
            res = subprocess.run([PY, "-m", "mdbench", *args], env=env, cwd=REPO_ROOT,
                                 capture_output=True, text=True, timeout=120)  # fmt: skip
            if check and res.returncode != 0:
                raise AssertionError(f"{args}: {res.returncode}\n{res.stdout}\n{res.stderr}")
            return res.stdout + res.stderr

        def config(self, name: str, replicate: int, **st) -> str:
            sel = {"n_steps": 40, "step_s": 0.25, "checkpoint_every": 5, "setup_s": 0.0,
                   "busy": False, "alloc_mb": 0, "fail_at_step": None}  # fmt: skip
            sel.update(st)
            doc = {"branch": "z", "system": "selftest", "level": "L0", "method": "steps",
                   "replicate": replicate, "selftest": sel,
                   "output": {"root": str(tmp_path / "runs")}}  # fmt: skip
            p = tmp_path / f"{name}.yml"
            p.write_text(yaml.safe_dump(doc))
            return str(p)

        def daemon(self, *args: str) -> subprocess.Popen[bytes]:
            log = (tmp_path / "daemon.log").open("ab")
            p = subprocess.Popen([PY, "-m", "mdbench", "sched", "start", "--foreground",
                                  "--poll", "0.5", *args], env=env, cwd=REPO_ROOT,
                                 stdout=log, stderr=subprocess.STDOUT)  # fmt: skip
            self.procs.append(p)
            return p

        def job(self, jid: int) -> dict:
            from mdbench.sched import db

            return dict(db.job(db.connect(), jid))

        def wait(self, jid: int, states: tuple[str, ...], timeout: float = 90.0) -> dict:
            t0 = time.time()
            while time.time() - t0 < timeout:
                j = self.job(jid)
                if j["state"] in states:
                    return j
                time.sleep(0.3)
            log = (tmp_path / "daemon.log").read_text()
            raise AssertionError(f"job {jid} stuck in {self.job(jid)['state']}\n{log[-3000:]}")

        def progress(self, jid: int) -> float:
            return float(progress.read(self.job(jid)["rundir"]).get("overall") or 0.0)

        def prediction(self, replicate: int) -> float:
            import pyarrow.parquet as pq

            t = pq.read_table(tmp_path / "results" / "z.parquet").to_pandas()
            return float(t[t.replicate == replicate].prediction.iloc[0])

    s = S()
    yield s
    for p in s.procs:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()


def _until(pred, timeout=60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.2)
    raise AssertionError("condition not reached")


@pytest.mark.slow
def test_e2e_stop_resume_time_limit_and_result(sched):
    cfg = sched.config("a", 1)
    sched.cli("submit", cfg, "--cpus", "2t", "--gpu", "0", "--mem", "1G")
    d = sched.daemon()
    _until(lambda: sched.progress(1) > 0.2)
    sched.cli("stop", "1")
    j = sched.wait(1, ("paused",))
    assert j["reason"] == "stopped by you"
    seen = json.loads(next(Path(j["rundir"]).glob("seen.json")).read_text())
    assert len(seen["affinity"]) == 2 and seen["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert seen["nice"] >= 10
    sched.cli("resume", "1", "--time", "0.1m")  # 6 s: hits its own time limit
    j = sched.wait(1, ("paused",))
    assert "time limit" in j["reason"]
    sched.cli("resume", "1", "--no-time")
    sched.wait(1, ("done",))
    assert sched.prediction(1) == _chain(40, 1)  # three sessions, same number as one
    acct = sched.cli("acct", "1")
    assert acct.count("\n") >= 4 and "time limit" in acct
    d.send_signal(signal.SIGTERM)
    assert d.wait(30) == 0


@pytest.mark.slow
def test_e2e_kill9_job_and_scheduler(sched):
    sched.cli("submit", sched.config("k", 2, n_steps=60), "--cpus", "1t", "--gpu", "0",
              "--mem", "1G")  # fmt: skip
    d = sched.daemon()
    _until(lambda: sched.progress(1) > 0.25)
    os.kill(int(json.loads((Path(sched.job(1)["rundir"]) / "progress.json").read_text())["pid"]),
            signal.SIGKILL)  # fmt: skip
    # re-queued as interrupted, restarted from its checkpoint
    _until(lambda: "interrupted" in sched.cli("acct", "1"))
    sched.wait(1, ("running",))
    _until(lambda: sched.progress(1) > 0.6)
    d.kill()  # the scheduler dies; the job lives on in its own session
    d.wait(10)
    pid = json.loads((Path(sched.job(1)["rundir"]) / "progress.json").read_text())["pid"]
    os.kill(pid, 0)
    d2 = sched.daemon()
    _until(lambda: "adopted" in (sched.root / "daemon.log").read_text())
    sched.wait(1, ("done",))
    assert sched.prediction(2) == _chain(60, 2)
    d2.send_signal(signal.SIGTERM)
    d2.wait(30)


@pytest.mark.slow
def test_e2e_drain_requeues_and_concurrency(sched):
    sched.cli("submit", sched.config("c1", 3, n_steps=80), "--cpus", "4t", "--gpu", "0",
              "--mem", "1G")  # fmt: skip
    sched.cli("submit", sched.config("c2", 4, n_steps=80), "--cpus", "4t", "--gpu", "0",
              "--mem", "1G")  # fmt: skip
    sched.cli("submit", sched.config("c3", 5, n_steps=4), "--cpus", "all", "--gpu", "0",
              "--mem", "1G")  # fmt: skip
    d = sched.daemon()
    sched.wait(1, ("running",))
    sched.wait(2, ("running",))
    time.sleep(2)
    assert sched.job(3)["state"] == "pending" and "CPU" in sched.job(3)["reason"]
    a1 = json.loads(next(Path(sched.job(1)["rundir"]).glob("seen.json")).read_text())["affinity"]
    a2 = json.loads(next(Path(sched.job(2)["rundir"]).glob("seen.json")).read_text())["affinity"]
    assert len(a1) == len(a2) == 4 and not set(a1) & set(a2)
    d.send_signal(signal.SIGTERM)  # `mdbench sched stop`: pause all, requeue, exit
    assert d.wait(60) == 0
    for jid in (1, 2):
        j = sched.job(jid)
        assert j["state"] == "pending" and "scheduler stopped" in j["reason"]
    d = sched.daemon()
    for jid in (1, 2, 3):
        sched.wait(jid, ("done",), timeout=120)
    assert sched.prediction(3) == _chain(80, 3) and sched.prediction(4) == _chain(80, 4)
    d.send_signal(signal.SIGTERM)
    d.wait(30)


@pytest.mark.slow
def test_e2e_failures_memory_cap_and_dependencies(sched):
    from mdbench.sched.resources import systemd_scope_available

    sched.cli("submit", sched.config("f", 6, fail_at_step=3), "--cpus", "1t", "--gpu", "0",
              "--mem", "1G")  # fmt: skip
    sched.cli("submit", sched.config("dep", 7, n_steps=2), "--cpus", "1t", "--gpu", "0",
              "--mem", "1G", "--after", "1")  # fmt: skip
    sched.cli("submit", sched.config("oom", 8, alloc_mb=800), "--cpus", "1t", "--gpu", "0",
              "--mem", "0.3G")  # fmt: skip
    out = sched.cli("submit", sched.config("dup", 6, fail_at_step=3), "--gpu", "0", check=False)
    assert "already runs this config" in out
    d = sched.daemon("--exit-when-idle")
    j = sched.wait(1, ("failed",))
    assert "failing on purpose" in j["reason"] or "exit 1" in j["reason"]
    assert sched.wait(2, ("held",))["reason"].startswith("a dependency")
    j = sched.wait(3, ("failed",))
    if systemd_scope_available():
        assert "memory cap" in j["reason"], j["reason"]
    assert d.wait(60) == 0  # nothing left that can start


@pytest.mark.slow
def test_e2e_session_budget_plan(sched):
    """`sched start --minutes`: the plan finishes what fits, the rest pauses at the end."""
    sched.cli("submit", sched.config("short", 9, n_steps=8), "--cpus", "1t", "--gpu", "0",
              "--mem", "1G", "--est", "0.1m", "--min-slice", "0")  # fmt: skip
    sched.cli("submit", sched.config("long", 10, n_steps=400), "--cpus", "1t", "--gpu", "0",
              "--mem", "1G", "--est", "100m", "--min-slice", "0", "--priority", "1")  # fmt: skip
    out = sched.cli("plan", "--minutes", "0.75m")
    assert "finish" in out and "partial" in out
    d = sched.daemon("--minutes", "0.75")
    assert d.wait(120) == 0  # exits when the session budget is used
    assert sched.job(1)["state"] == "done"
    j = sched.job(2)
    assert j["state"] == "pending" and j["reason"] == "session budget used"
    assert 0.0 < sched.progress(2) < 1.0


@pytest.mark.slow
def test_e2e_split_run_side_by_side(sched):
    """`submit --split`: parts run at once, one is stopped and resumed, combine adds the row."""
    cfg = Path(sched.config("split", 11, n_steps=24, n_parts=3))
    cfg.write_text(cfg.read_text().replace("method: steps", "method: split_steps"))
    out = sched.cli("submit", str(cfg), "--split", "--cpus", "1t", "--gpu", "0", "--mem", "1G")
    assert "3 part job(s) and a combine job" in out
    d = sched.daemon("--exit-when-idle")
    for jid in (1, 2, 3):
        sched.wait(jid, ("running",))
    assert "waiting for job(s) 1,2,3" in sched.job(4)["reason"]
    _until(lambda: sched.progress(2) > 0.2)
    sched.cli("stop", "2")
    sched.wait(2, ("paused",))
    for jid in (1, 3):
        sched.wait(jid, ("done",))
    assert sched.job(4)["state"] == "pending"  # a paused part holds the combine step back
    sched.cli("resume", "2")
    if d.poll() is not None:  # it was idle for a moment while job 2 was paused
        d = sched.daemon("--exit-when-idle")
    sched.wait(4, ("done",))
    assert sched.prediction(11) == sum(_chain(24, f"11.p{i}") for i in range(3))
    st = json.loads((Path(sched.job(4)["rundir"]) / "status.json").read_text())
    assert st["parts"]["p1"]["history"][0]["alloc"]["n_threads"] == 1  # each part's resources
    assert d.wait(60) == 0


@pytest.mark.parametrize(
    ("config", "env"),
    [
        ("a_t4l_l3_cavity_water1.yml", "mdbench-fe"),
        ("a_t4l_l3_cavity_shift.yml", "mdbench-md"),
        ("a_cb7_l3_abfe_s1_g1.yml", "mdbench-fe"),
        ("a_t4l_l4_mlmm_benzene.yml", "mdbench-ml"),
        ("d_ksi_l2_md.yml", "mdbench-md"),
    ],
)
def test_env_for_each_kind_of_run(config, env):
    from mdbench.config import load_config
    from mdbench.sched.cli import _env_for

    assert _env_for(load_config(REPO_ROOT / "configs" / config)) == env


@pytest.mark.slow
def test_e2e_job_already_running_by_hand_is_refused_once(sched):
    """The other process owns status.json, so its "running" must not read as a crash."""
    from mdbench import parts
    from mdbench.config import load_config, run_dir

    cfg = sched.config("busy", 77, n_steps=4)
    sched.cli("submit", cfg, "--cpus", "1t", "--gpu", "0", "--mem", "1G")
    rd = run_dir(load_config(cfg))
    with parts.run_lock(rd):
        (rd / "status.json").write_text(json.dumps({"state": "running"}))
        sched.daemon()
        j = sched.wait(1, ("paused", "failed"))
    assert j["state"] == "paused" and "already running" in j["reason"]
    sched.cli("resume", "1")
    sched.wait(1, ("done",))
