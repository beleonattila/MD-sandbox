"""Cost of runs that did not have the whole GPU.

``wall_clock_s`` in a results row is always the raw time spent. A session that the scheduler
gave half the GPU takes about twice as long, though, and the ladder plots compare methods, not
schedules. So when such a run finishes its sessions are kept in
``results/<branch>.sessions.jsonl`` (``runs/`` is disposable, this is not), and scores and
plots scale the time to what the full GPU would have needed. The scaled rows are flagged.

Some rows include the time of an earlier run they build on (L4 contains L3, an MSM contains its
trajectories). A runner declares that with :func:`borrow`, and each piece is then scaled by the
sessions of the run that spent it.

Speed against GPU share was measured on this laptop on 2026-11-28 (docs/SCHEDULER.md). CPU
threads are not corrected for: the MD here is GPU-bound.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mdbench import parts
from mdbench.schema import results_dir

BORROWED_NAME = "borrowed.json"
GPU_SHARE_PCT = (0.0, 25.0, 50.0, 100.0)
RELATIVE_SPEED = (0.0, 0.23, 0.55, 1.0)


def _share(session: Mapping[str, Any]) -> float:
    """GPU share of one session in percent; 100 if unrecorded, by hand, or CPU-only."""
    pct = (session.get("alloc") or {}).get("gpu_pct")
    return 100.0 if not pct else float(pct)


def full_speed_factor(history: Sequence[Mapping[str, Any]]) -> float:
    """Full-GPU time divided by raw time over a run's sessions (1.0 if never throttled)."""
    timed = [(float(s["seconds"]), _share(s)) for s in history if s.get("seconds")]
    raw = sum(t for t, _ in timed)
    if raw <= 0:
        return 1.0
    return float(sum(t * np.interp(p, GPU_SHARE_PCT, RELATIVE_SPEED) for t, p in timed) / raw)


def _path(branch: str, directory: Path | None = None) -> Path:
    return (directory or results_dir()) / f"{branch}.sessions.jsonl"


def run_history(run_dir: Path) -> list[dict[str, Any]]:
    """Sessions of a run from its ``status.json``, with those of its parts if it was split."""
    try:
        history = list(json.loads((run_dir / "status.json").read_text()).get("history") or [])
    except (OSError, ValueError):
        history = []
    for part in parts.summary(run_dir).values():
        history += part["history"]
    return history


def borrow(
    run_dir: Path, system: str, seconds: float, branch: str, source_dir: Path, source_hash: str
) -> None:
    """Declare that rows of ``system`` (``"*"``: all) include ``seconds`` spent by another run.

    The source's sessions come from its run directory, or from ``results/`` once that is gone.
    Declaring the same source again replaces the earlier entry, so a resumed run may repeat it.
    """
    history = run_history(source_dir)
    if not history and _path(branch).exists():
        for line in _path(branch).read_text().splitlines():
            e = json.loads(line)
            if e["config_hash"].startswith(source_hash):
                history = e["sessions"]
    doc = read_borrowed(run_dir)
    doc.setdefault(system, {})[source_dir.name] = {"seconds": seconds, "sessions": history}
    (run_dir / BORROWED_NAME).write_text(json.dumps(doc, indent=1))


def read_borrowed(run_dir: Path) -> dict[str, dict[str, Any]]:
    """What :func:`borrow` wrote: ``{system: {source: {"seconds", "sessions"}}}``."""
    path = run_dir / BORROWED_NAME
    return json.loads(path.read_text()) if path.exists() else {}


def record_sessions(
    branch: str,
    config_hash: str,
    code_version: str,
    history: Sequence[Mapping[str, Any]],
    borrowed: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Keep a finished run's sessions if it, or a run it borrowed from, was throttled."""
    sources = [b["sessions"] for by in (borrowed or {}).values() for b in by.values()]
    if all(_share(s) >= 100.0 for h in (history, *sources) for s in h):
        return
    entry = {"config_hash": config_hash, "code_version": code_version, "sessions": list(history)}
    if borrowed:
        entry["borrowed"] = borrowed
    with _path(branch).open("a") as f:
        f.write(json.dumps(entry) + "\n")


def at_full_speed(df: pd.DataFrame, branch: str, directory: Path | None = None) -> pd.DataFrame:
    """``df`` with ``wall_clock_s`` at full GPU speed and a ``cost_scaled`` flag."""
    out = df.copy()
    out["cost_scaled"] = False
    path = _path(branch, directory)
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        e = json.loads(line)
        hit = (out["config_hash"] == e["config_hash"]) & (out["code_version"] == e["code_version"])
        own = full_speed_factor(e["sessions"])
        borrowed = e.get("borrowed") or {}
        for i in out.index[hit]:
            system = out.at[i, "system"] if "system" in out else None
            sources = [b for k in ("*", system) for b in borrowed.get(k, {}).values()]
            raw = sum(b["seconds"] for b in sources)
            scaled = sum(b["seconds"] * full_speed_factor(b["sessions"]) for b in sources)
            out.at[i, "wall_clock_s"] = (out.at[i, "wall_clock_s"] - raw) * own + scaled
            out.at[i, "cost_scaled"] = True
    return out


__all__ = [
    "at_full_speed",
    "borrow",
    "full_speed_factor",
    "read_borrowed",
    "record_sessions",
    "run_history",
]
