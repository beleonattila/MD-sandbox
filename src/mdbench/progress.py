"""Progress heartbeat: ``progress.json`` in the run directory, read by ``mdbench watch``.

``mdbench run`` binds the run directory (:func:`bind`). Engines then report work as they
go, from places that already poll :mod:`mdbench.budget` between chunks, so reporting
costs nothing measurable:

- :func:`phase` names what is happening: ``setup`` (minimise, equilibrate, ABFE set-up),
  ``production``, or ``analysis``.
- :func:`update` reports work done out of the total, in the engine's own unit (ns,
  iterations), and the last point that is safe on disk (``checkpoint``).
- :func:`stage` splits a run into sequential parts (ABFE guest/leg, umbrella window), so
  the overall fraction is ``(index + done/total) / n_stages``.

Writes are throttled (every few seconds, always on a phase/stage change or a new
checkpoint) and atomic (write a temporary file, then rename). Unbound, every call is a
no-op, so engines behave as before in tests and ad-hoc use.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FILE_NAME = "progress.json"
MIN_INTERVAL_S = 5.0

_path: Path | None = None
_doc: dict[str, Any] = {}
_last_write = 0.0


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def bind(run_dir: str | Path, session: int = 1) -> None:
    """Start reporting into ``run_dir/progress.json`` for this session."""
    global _path, _doc, _last_write
    _path = Path(run_dir) / FILE_NAME
    _doc = {
        "session": int(session),
        "session_started_utc": _now(),
        "session_started_unix": time.time(),
        "phase": "setup",
        "stage": None,
        "stage_index": 0,
        "n_stages": 1,
        "done": 0.0,
        "total": None,
        "unit": None,
        "checkpoint": None,
        "overall": _carry_overall(_path),
        "rate_t0_unix": None,  # first production report of this session
        "rate_f0": None,
        "pid": os.getpid(),
    }
    _last_write = 0.0
    _write()


def unbind() -> None:
    """Stop reporting (final state stays on disk)."""
    global _path
    if _path is not None:
        _write()
    _path = None


def bound() -> bool:
    """True while a run directory is bound."""
    return _path is not None


def _carry_overall(path: Path) -> float:
    """Overall fraction a previous session reached, so a resumed run does not show 0%."""
    try:
        return float(json.loads(path.read_text()).get("overall") or 0.0)
    except (OSError, ValueError):
        return 0.0


def phase(name: str) -> None:
    """Name the current phase: setup, production, analysis."""
    if _path is None or _doc.get("phase") == name:
        return
    _doc["phase"] = name
    _write()


def stage(label: str, index: int, n_stages: int) -> None:
    """Enter stage ``index`` (0-based) of ``n_stages`` sequential parts of the run."""
    if _path is None:
        return
    _doc.update(stage=str(label), stage_index=int(index), n_stages=max(1, int(n_stages)))
    _doc.update(done=0.0, total=None, checkpoint=None)
    _doc["overall"] = max(float(_doc.get("overall") or 0.0), index / max(1, n_stages))
    _write()


def update(
    done: float, total: float, unit: str, *, checkpoint: float | None = None, force: bool = False
) -> None:
    """Report ``done`` of ``total`` (in ``unit``) for the current stage."""
    global _last_write
    if _path is None:
        return
    new_chk = checkpoint is not None and checkpoint != _doc.get("checkpoint")
    _doc.update(done=float(done), total=float(total), unit=str(unit))
    if checkpoint is not None:
        _doc["checkpoint"] = float(checkpoint)
    frac = min(1.0, float(done) / float(total)) if total else 0.0
    n = int(_doc["n_stages"])
    _doc["overall"] = (int(_doc["stage_index"]) + frac) / n
    if _doc.get("phase") == "production" and _doc.get("rate_t0_unix") is None:
        _doc["rate_t0_unix"] = time.time()
        _doc["rate_f0"] = _doc["overall"]
    if force or new_chk or time.monotonic() - _last_write >= MIN_INTERVAL_S:
        _write()


def _write() -> None:
    global _last_write
    if _path is None:
        return
    _doc["updated_utc"] = _now()
    _doc["updated_unix"] = time.time()
    tmp = _path.with_name(f".{FILE_NAME}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(_doc, indent=1))
        os.replace(tmp, _path)
    except OSError:
        return  # never let progress reporting break a run
    _last_write = time.monotonic()


def read(run_dir: str | Path) -> dict[str, Any]:
    """The run directory's progress document, or ``{}``."""
    try:
        return json.loads((Path(run_dir) / FILE_NAME).read_text())
    except (OSError, ValueError):
        return {}


__all__ = ["FILE_NAME", "bind", "bound", "phase", "read", "stage", "unbind", "update"]
