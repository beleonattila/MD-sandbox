"""Splitting one run into parts that separate processes can do, then combining them.

Some runners consist of independent pieces: the two legs of an ABFE, the windows of an
umbrella run. A branch module declares them with :func:`mdbench.registry.register_parts`.
Then, for the *same config* (same ``config_hash``, same run directory):

- ``mdbench run CONFIG --part NAME`` does one part and appends no rows;
- ``mdbench run CONFIG --combine`` checks that every part is finished, then calls the ordinary
  runner, which finds the finished pieces, analyses them and emits the rows;
- ``mdbench run CONFIG`` without either flag still does everything in one process.

Each part keeps its own ``status.json``, ``progress.json`` and resolved config in
``<run dir>/parts/<NAME>/``, so parts running side by side never write the same file. The
physics output goes where the one-process run puts it, so the two ways can be mixed: a run
paused halfway can be split, and a split run can be finished without the scheduler.

:func:`run_lock` keeps them from overlapping: a whole or combine run holds the run directory
exclusively, parts share it, and each part is held by one process.
"""

from __future__ import annotations

import fcntl
import json
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from mdbench.registry import PartSpec, get_parts

COMBINE = "@combine"  # the scheduler's name for the combine step; never a valid part name
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class RunBusy(RuntimeError):
    """Another process is working on this run directory (or on this part of it)."""


class PartsError(RuntimeError):
    """Unknown part, runner that cannot be split, or parts missing at the combine step."""


def spec_for(cfg: Mapping[str, Any]) -> PartSpec:
    """The part declaration of ``cfg``'s runner; raises :class:`PartsError` without one."""
    key = (cfg["branch"], cfg["system"], cfg["level"], cfg["method"])
    spec = get_parts(*key)
    if spec is None:
        raise PartsError(f"{'/'.join(key)} cannot be split into parts")
    return spec


def part_names(cfg: Mapping[str, Any]) -> list[str]:
    """Names of the parts, in the order the one-process run does them."""
    names = [str(n) for n in spec_for(cfg).names(cfg)]
    bad = [n for n in names if not _NAME_RE.match(n)]
    if bad or len(set(names)) != len(names):
        raise PartsError(f"invalid or repeated part names: {bad or names}")
    return names


def check_name(cfg: Mapping[str, Any], part: str) -> None:
    """Raise :class:`PartsError` unless ``part`` is one of this config's parts."""
    names = part_names(cfg)
    if part not in names:
        raise PartsError(f"no part {part!r}; this config has: {', '.join(names)}")


def missing(cfg: Mapping[str, Any], run_dir: Path) -> list[str]:
    """Parts whose output is not complete yet."""
    spec = spec_for(cfg)
    return [n for n in part_names(cfg) if not spec.done(cfg, run_dir, n)]


def part_dir(run_dir: Path, part: str) -> Path:
    """Where a part keeps its bookkeeping (not its physics output)."""
    return run_dir / "parts" / part


def summary(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Per part that has run: state, cumulative seconds, sessions (with allocations), code."""
    out: dict[str, dict[str, Any]] = {}
    for d in sorted((run_dir / "parts").glob("*")):
        try:
            st = json.loads((d / "status.json").read_text())
        except (OSError, ValueError):
            continue
        try:
            meta = yaml.safe_load((d / "config.resolved.yml").read_text())["_meta"]
        except (OSError, KeyError, TypeError, yaml.YAMLError):
            meta = {}
        out[d.name] = {
            "state": st.get("state"),
            "elapsed_s": float(st.get("elapsed_s") or 0.0),
            "history": st.get("history") or [],
            "code_version": meta.get("code_version"),
        }
    return out


def total_seconds(parts: Mapping[str, Mapping[str, Any]]) -> float:
    """Summed time of all parts: what one process would have spent, not the elapsed time."""
    return round(sum(float(p["elapsed_s"]) for p in parts.values()), 1)


@contextmanager
def run_lock(run_dir: Path, part: str | None = None) -> Iterator[None]:
    """Hold the run directory (``part=None``) or one part of it; :class:`RunBusy` if taken."""
    run_dir.mkdir(parents=True, exist_ok=True)
    wanted = [(run_dir / ".run.lock", fcntl.LOCK_EX if part is None else fcntl.LOCK_SH)]
    if part is not None:
        part_dir(run_dir, part).mkdir(parents=True, exist_ok=True)
        wanted.append((part_dir(run_dir, part) / ".run.lock", fcntl.LOCK_EX))
    held = []
    try:
        for path, mode in wanted:
            fh = path.open("w")
            held.append(fh)
            try:
                fcntl.flock(fh, mode | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RunBusy(f"{path.parent} is in use by another mdbench run") from None
        yield
    finally:
        for fh in held:
            fh.close()


__all__ = [
    "COMBINE",
    "PartsError",
    "RunBusy",
    "check_name",
    "missing",
    "part_dir",
    "part_names",
    "run_lock",
    "spec_for",
    "summary",
    "total_seconds",
]
