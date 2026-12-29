"""Scheduler state: one SQLite file, ``runs/sched/sched.db`` (``$MDBENCH_SCHED_DIR`` overrides).

Two tables:

- ``jobs``: one row per ``mdbench submit``. ``state`` is one of
  ``pending`` (waiting for resources or dependencies), ``held`` (kept out of scheduling),
  ``running``, ``paused`` (stopped by you or by its own time limit; ``mdbench resume``
  puts it back), ``done`` (its rows are in ``results/``), ``failed``, ``cancelled``.
  ``request`` is the resource request as JSON; ``control`` carries a request from the CLI
  to the daemon (``stop`` or ``cancel``), so the CLI never signals processes itself.
- ``sessions``: one row per launch of a job, with the allocation it had, how far it got,
  and how it ended. This is the accounting (``mdbench acct``) and the history the time
  estimates learn from.

A run that was split (``mdbench submit --split``) is several jobs with one ``chash``: one per
``part``, whose ``rundir`` is the part's bookkeeping directory, and the combine step.

The truth about a run stays in its run directory (``status.json``, ``progress.json``) and
in ``results/``; this database only adds the queue around it. Like everything under
``runs/`` it is disposable: delete it and the run directories still resume.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mdbench import REPO_ROOT

ACTIVE = ("pending", "held", "running", "paused")
FINAL = ("done", "failed", "cancelled")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    config TEXT NOT NULL,
    env TEXT NOT NULL,
    branch TEXT NOT NULL,
    key TEXT NOT NULL,             -- branch/system/level/method
    chash TEXT NOT NULL,
    rundir TEXT NOT NULL,
    pausable INTEGER NOT NULL,
    request TEXT NOT NULL,         -- resources.Request as JSON
    priority INTEGER NOT NULL DEFAULT 0,
    after TEXT NOT NULL DEFAULT '', -- comma-separated job ids that must be done first
    est_min REAL,                  -- user estimate of the total run time, minutes
    state TEXT NOT NULL,
    control TEXT,                  -- stop | cancel, picked up by the daemon
    reason TEXT NOT NULL DEFAULT '',
    interrupts INTEGER NOT NULL DEFAULT 0,
    part TEXT NOT NULL DEFAULT '', -- '' whole run, a part's name, or @combine (mdbench.parts)
    submitted_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    pid INTEGER,
    unit TEXT,
    started_utc TEXT NOT NULL,
    started_unix REAL NOT NULL,
    ended_utc TEXT,
    seconds REAL,
    alloc TEXT NOT NULL,           -- resources.Allocation summary as JSON
    limit_min REAL,                -- time given to this session (null = none)
    limit_by TEXT,                 -- job | session | null: which limit was binding
    overall_start REAL,
    overall_end REAL,
    exit_code INTEGER,
    outcome TEXT,                  -- done | paused | requeued | failed | interrupted | cancelled
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS sessions_job ON sessions(job_id);
"""


def sched_dir() -> Path:
    """Directory of the scheduler's state, logs, lock and MPS pipes."""
    env = os.environ.get("MDBENCH_SCHED_DIR")
    d = Path(env) if env else REPO_ROOT / "runs" / "sched"
    d.mkdir(parents=True, exist_ok=True)
    return d


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Open (and create) the database. WAL mode: the CLI reads while the daemon writes."""
    path = path or sched_dir() / "sched.db"
    con = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA busy_timeout=30000")
    con.executescript(_SCHEMA)
    if "part" not in {r["name"] for r in con.execute("PRAGMA table_info(jobs)")}:
        try:  # a database from before runs could be split
            con.execute("ALTER TABLE jobs ADD COLUMN part TEXT NOT NULL DEFAULT ''")
        except sqlite3.OperationalError as err:
            if "duplicate column" not in str(err):  # another process just added it
                raise
    return con


@contextmanager
def tx(con: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """An immediate (write-locking) transaction."""
    con.execute("BEGIN IMMEDIATE")
    try:
        yield con
    except BaseException:
        con.execute("ROLLBACK")
        raise
    con.execute("COMMIT")


def job(con: sqlite3.Connection, job_id: int) -> sqlite3.Row:
    row = con.execute("SELECT * FROM jobs WHERE id=?", (int(job_id),)).fetchone()
    if row is None:
        raise KeyError(f"no job {job_id}")
    return row


def jobs(con: sqlite3.Connection, states: tuple[str, ...] | None = None) -> list[sqlite3.Row]:
    if states:
        q = f"SELECT * FROM jobs WHERE state IN ({','.join('?' * len(states))}) ORDER BY id"
        return list(con.execute(q, states))
    return list(con.execute("SELECT * FROM jobs ORDER BY id"))


def set_job(con: sqlite3.Connection, job_id: int, **cols: Any) -> None:
    cols["updated_utc"] = now_utc()
    sets = ", ".join(f"{k}=?" for k in cols)
    con.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*cols.values(), int(job_id)))


def sessions(con: sqlite3.Connection, job_id: int | None = None) -> list[sqlite3.Row]:
    if job_id is None:
        return list(con.execute("SELECT * FROM sessions ORDER BY id"))
    return list(con.execute("SELECT * FROM sessions WHERE job_id=? ORDER BY id", (job_id,)))


def open_session(con: sqlite3.Connection, job_id: int) -> sqlite3.Row | None:
    """The session of ``job_id`` that has not ended, if any."""
    return con.execute(
        "SELECT * FROM sessions WHERE job_id=? AND ended_utc IS NULL ORDER BY id DESC LIMIT 1",
        (job_id,),
    ).fetchone()


def deps(row: sqlite3.Row) -> list[int]:
    return [int(x) for x in str(row["after"] or "").split(",") if x.strip()]


__all__ = [
    "ACTIVE",
    "FINAL",
    "connect",
    "deps",
    "job",
    "jobs",
    "now_utc",
    "open_session",
    "sched_dir",
    "sessions",
    "set_job",
    "tx",
]
