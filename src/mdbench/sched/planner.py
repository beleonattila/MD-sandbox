"""Remaining-time estimates and the knapsack DP that fills a time budget.

**Estimates** (:func:`estimate`), best source first:

1. ``measured``: the run has made progress. Remaining = elapsed / fraction done × fraction
   left, from ``status.json`` (cumulative seconds, set-up included) and ``progress.json``.
   When the GPU share changes between sessions, the time is scaled by the share ratio
   (measured on this laptop: speed tracks the MPS percentage within ~10 %).
2. ``history``: an earlier job with the same ``config_hash`` finished; its total seconds.
3. ``user``: ``mdbench submit --est``.
4. unknown: the planner can still give the job a slice if it can pause, but cannot plan
   to finish it.

**Planning** (:func:`plan`): given a budget of B minutes and the waiting jobs, choose
which jobs to finish and which one job to run partially (it goes last and pauses at the
end of the budget, since running jobs are never moved), maximising

    value = Σ 2^priority × (minutes of work + completion bonus if the job finishes)

The bonus (default 60 min of value) is the point: a finished job yields a results row, so
finishing a short job beats nudging a long one along. The DP is a 0/1 knapsack over
B/unit time slots with one extra state bit for "the partial job is used":
O(jobs × slots²), microseconds for a night's queue. Re-planning after every job ends
makes it adaptive: as estimates are corrected by measured throughput, the rest of the
night is re-optimised.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from mdbench import parts, progress
from mdbench.sched.resources import Request


@dataclass
class Estimate:
    remaining_min: float | None
    total_min: float | None
    fraction: float
    source: str  # measured | history | user | unknown


def _status(rundir: Path) -> dict:
    try:
        return json.loads((rundir / "status.json").read_text())
    except (OSError, ValueError):
        return {}


def estimate(con: sqlite3.Connection, job: sqlite3.Row) -> Estimate:
    """Best available estimate of the minutes this job still needs at its requested share."""
    if job["part"] == parts.COMBINE:  # minutes of analysis; its run dir's progress is the parts'
        return Estimate(job["est_min"], job["est_min"], 0.0, "user")
    rundir = Path(job["rundir"])
    req = Request.from_json(job["request"])
    prog = progress.read(rundir)
    st = _status(rundir)
    frac = float(prog.get("overall") or 0.0)
    elapsed = float(st.get("elapsed_s") or 0.0)
    if (
        st.get("state") == "running"
        and prog.get("updated_unix")
        and prog.get("session_started_unix")
    ):
        # add the part of the current session not yet folded into status.json
        elapsed += max(0.0, float(prog["updated_unix"]) - float(prog["session_started_unix"]))
    if frac >= 0.01 and elapsed > 60:
        scale = 1.0
        hist = [h for h in st.get("history") or [] if h.get("alloc")]
        if hist and req.gpu > 0:
            past = int(hist[-1]["alloc"].get("gpu_pct") or 100)
            if past > 0:
                scale = past / max(1, req.gpu)
        total = elapsed / frac / 60.0
        return Estimate(total * (1 - frac) * scale, total, frac, "measured")
    row = con.execute(
        "SELECT SUM(s.seconds) AS secs FROM sessions s JOIN jobs j ON s.job_id=j.id "
        "WHERE j.chash=? AND j.part=? AND j.state='done' AND j.id<>?",
        (job["chash"], job["part"], job["id"]),
    ).fetchone()
    if row and row["secs"]:
        tot = float(row["secs"]) / 60.0
        return Estimate(tot * (1 - frac), tot, frac, "history")
    if job["est_min"]:
        tot = float(job["est_min"])
        return Estimate(tot * (1 - frac), tot, frac, "user")
    return Estimate(None, None, frac, "unknown")


@dataclass
class Item:
    job_id: int
    priority: int
    remaining_min: float | None
    min_slice_min: float
    pausable: bool


@dataclass
class Choice:
    job_id: int
    minutes: float
    finishes: bool


def plan(
    items: list[Item],
    budget_min: float,
    unit_min: float | None = None,
    bonus_min: float = 60.0,
) -> list[Choice]:
    """Optimal set of jobs to run in ``budget_min`` (finished ones first, the partial last).

    ``unit_min`` is the slot size: 5 min for budgets of 4 h and more, finer below (at least
    48 slots), so short sessions still plan sensibly.
    """
    if unit_min is None:
        unit_min = max(0.05, min(5.0, budget_min / 48.0))
    slots = int(budget_min / unit_min + 1e-9)
    if slots <= 0 or not items:
        return []
    neg = -math.inf
    # best[p][t]: max value using t slots, p = partial job used (0/1); keep choice trails
    best = [[neg] * (slots + 1) for _ in range(2)]
    best[0][0] = 0.0
    trail: list[list[list[tuple[int, int] | None]]] = []  # per item: [p][t] -> (kind, cost)
    for it in items:
        w = 2.0 ** int(it.priority)
        new = [row[:] for row in best]
        back: list[list[tuple[int, int] | None]] = [[None] * (slots + 1) for _ in range(2)]
        full_cost = None
        if it.remaining_min is not None:
            full_cost = max(1, math.ceil(it.remaining_min / unit_min))
        min_c = max(1, math.ceil(it.min_slice_min / unit_min))
        for p in (0, 1):
            for t in range(slots + 1):
                if best[p][t] == neg:
                    continue
                if full_cost is not None and t + full_cost <= slots:  # finish it
                    v = best[p][t] + w * (it.remaining_min + bonus_min)
                    if v > new[p][t + full_cost]:
                        new[p][t + full_cost] = v
                        back[p][t + full_cost] = (1, full_cost)
                if p == 0 and it.pausable:  # run it partially, last
                    hi = slots - t if full_cost is None else min(slots - t, full_cost - 1)
                    for c in range(min_c, hi + 1):
                        v = best[0][t] + w * c * unit_min
                        if v > new[1][t + c]:
                            new[1][t + c] = v
                            back[1][t + c] = (2, c)
        best = new
        trail.append(back)
    # best end state
    p_end, t_end, v_end = 0, 0, neg
    for p in (0, 1):
        for t in range(slots + 1):
            if best[p][t] > v_end:
                p_end, t_end, v_end = p, t, best[p][t]
    choices: list[Choice] = []
    partial: Choice | None = None
    p, t = p_end, t_end
    for i in range(len(items) - 1, -1, -1):
        step = trail[i][p][t]
        if step is None:
            continue  # item i skipped in the optimal path at this state
        kind, cost = step
        it = items[i]
        if kind == 1:
            choices.append(Choice(it.job_id, float(it.remaining_min or 0.0), True))
            t -= cost
        else:
            partial = Choice(it.job_id, cost * unit_min, False)
            t -= cost
            p = 0
    order = {it.job_id: (-it.priority, n) for n, it in enumerate(items)}
    choices.sort(key=lambda c: order[c.job_id])
    if partial is not None:
        choices.append(partial)
    return choices


__all__ = ["Choice", "Estimate", "Item", "estimate", "plan"]
