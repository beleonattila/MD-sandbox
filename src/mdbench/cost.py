"""Cost of runs that did not have the whole GPU.

``wall_clock_s`` in a results row is always the raw time spent. A session that the scheduler
gave half the GPU takes about twice as long, though, and the ladder plots compare methods, not
schedules. So when such a run finishes its sessions are kept in
``results/<branch>.sessions.jsonl`` (``runs/`` is disposable, this is not), and scores and
plots scale the time to what the full GPU would have needed. The scaled rows are flagged.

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

from mdbench.schema import results_dir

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


def record_sessions(
    branch: str, config_hash: str, code_version: str, history: Sequence[Mapping[str, Any]]
) -> None:
    """Keep the sessions of a finished run if any of them had less than the whole GPU."""
    if all(_share(s) >= 100.0 for s in history):
        return
    entry = {"config_hash": config_hash, "code_version": code_version, "sessions": list(history)}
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
        out.loc[hit, "wall_clock_s"] *= full_speed_factor(e["sessions"])
        out.loc[hit, "cost_scaled"] = True
    return out


__all__ = ["at_full_speed", "full_speed_factor", "record_sessions"]
