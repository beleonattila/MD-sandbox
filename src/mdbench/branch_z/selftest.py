"""A fake pausable job for testing the scheduler: ``configs/z_selftest.yml``.

It does ``n_steps`` steps of ``step_s`` seconds (CPU busy-loop or sleep), carries a hash
chain through them, and checkpoints the chain every ``checkpoint_every`` steps. The row's
``prediction`` is derived from the final chain value, so a run that was stopped, killed and
resumed any number of times must give exactly the same number as one uninterrupted run.
That is the resume-correctness check.

Method ``split_steps`` is ``selftest.n_parts`` such chains, which can also run as separate
parts (:mod:`mdbench.parts`); its number must not depend on how it was run either.

It also records what it saw (CPU affinity, thread variables, GPU visibility, MPS limits)
in ``seen.json``, can allocate memory to test the cap (``alloc_mb``), and can fail on
purpose (``fail_at_step``). It refuses to run unless ``MDBENCH_RESULTS_DIR`` points away
from ``results/``, so it can never add a row to the real benchmark.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mdbench import REPO_ROOT, budget, progress
from mdbench.registry import PartSpec, register, register_parts


def _guard() -> None:
    rd = os.environ.get("MDBENCH_RESULTS_DIR")
    if not rd or Path(rd).resolve() == (REPO_ROOT / "results").resolve():
        raise RuntimeError("selftest needs MDBENCH_RESULTS_DIR set to a scratch directory")


@register(branch="z", system="selftest", level="L0", method="steps", pausable=True)
def selftest(cfg: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    _guard()
    p = cfg["selftest"]
    n, dt = int(p["n_steps"]), float(p["step_s"])
    every = max(1, int(p.get("checkpoint_every", 10)))
    chk = run_dir / "selftest.chk.json"
    seen = {
        "affinity": sorted(os.sched_getaffinity(0)),
        "nice": os.nice(0),
        "env": {
            k: os.environ.get(k)
            for k in (
                "OPENMM_CPU_THREADS",
                "OMP_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
                "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT",
                "MDBENCH_ALLOC",
            )
        },
        "pid": os.getpid(),
    }
    (run_dir / "seen.json").write_text(json.dumps(seen, indent=1))
    progress.phase("setup")
    time.sleep(float(p.get("setup_s", 0.0)))
    step, state = 0, hashlib.sha256(str(cfg.get("replicate", 0)).encode()).hexdigest()
    if chk.exists():
        d = json.loads(chk.read_text())
        step, state = int(d["step"]), str(d["state"])
    hog = []
    if int(p.get("alloc_mb", 0)):
        for _ in range(int(p["alloc_mb"]) // 50):
            hog.append(bytearray(os.urandom(1) * (50 * 1024 * 1024)))
            time.sleep(0.05)
    progress.phase("production")
    fail_at = p.get("fail_at_step")
    while step < n:
        progress.update(step, n, "steps", checkpoint=step - step % every)
        if budget.stop_requested():
            chk.write_text(json.dumps({"step": step, "state": state}))
            raise budget.RunPaused(f"selftest paused at step {step}/{n}")
        if fail_at is not None and step == int(fail_at):
            raise RuntimeError(f"selftest: failing on purpose at step {step}")
        t = time.perf_counter()
        if p.get("busy", False):
            while time.perf_counter() - t < dt:
                pass
        else:
            time.sleep(dt)
        state = hashlib.sha256(f"{state}:{step}".encode()).hexdigest()
        step += 1
        if step % every == 0:
            tmp = chk.with_suffix(".tmp")
            tmp.write_text(json.dumps({"step": step, "state": state}))
            os.replace(tmp, chk)
    progress.update(n, n, "steps", checkpoint=n, force=True)
    progress.phase("analysis")
    return [
        {
            "prediction": float(int(state[:8], 16) % 1_000_000),
            "uncertainty": 0.0,
            "reference": None,
            "reference_source": None,
            "gpu": "none",
        }
    ]


def _chain_part(cfg: dict[str, Any], run_dir: Path, part: str) -> float:
    """One chain in ``<part>/``; read back if it is finished."""
    d = run_dir / part
    done = d / "result.json"
    if done.exists():
        return float(json.loads(done.read_text())["prediction"])
    d.mkdir(parents=True, exist_ok=True)
    row = selftest(dict(cfg, replicate=f"{cfg.get('replicate', 0)}.{part}"), d)[0]
    done.write_text(json.dumps({"prediction": row["prediction"]}))
    return float(row["prediction"])


def _part_names(cfg: Mapping[str, Any]) -> list[str]:
    return [f"p{i}" for i in range(int(cfg["selftest"]["n_parts"]))]


@register(branch="z", system="selftest", level="L0", method="split_steps", pausable=True)
def selftest_split(cfg: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    _guard()
    names = _part_names(cfg)
    total = 0.0
    for i, name in enumerate(names):
        progress.stage(name, i, len(names))
        total += _chain_part(cfg, run_dir, name)
    return [{"prediction": total, "uncertainty": 0.0, "gpu": "none"}]


def _run_part(cfg: dict[str, Any], run_dir: Path, part: str) -> None:
    _guard()
    _chain_part(cfg, run_dir, part)


def _part_needs(cfg: Mapping[str, Any], part: str) -> list[str]:
    i = int(part[1:])
    return [f"p{i - 1}"] if i and cfg["selftest"].get("chain", False) else []


register_parts(
    "z", "selftest", "L0", "split_steps",
    PartSpec(
        names=_part_names,
        run=_run_part,
        done=lambda cfg, rd, part: (rd / part / "result.json").exists(),
        needs=_part_needs,
    ),
)  # fmt: skip
