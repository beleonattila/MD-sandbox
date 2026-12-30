"""Collect the live numbers the teaching pages show, so no page can quote a stale result.

    python scripts/primer/level_data.py            # prints the JSON
    python scripts/primer/level_data.py out.json   # writes it

Every figure a page states about a result comes from here, which reads ``results/*.parquet``
and the scorer. Narrative text is written by hand; numbers are not.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
#: Pretty names, in ladder order, for the methods a level may have run.
LADDER: dict[str, list[str]] = {
    "a": ["L0", "L1", "L2", "L3", "L4"],
    "b": ["L0", "L1", "L2", "L3"],
    "c": ["L0", "L1", "L2", "L3"],
    "d": ["L0", "L1", "L2"],
    "e": ["L0", "L1", "L2", "L3", "L4"],
}


def _errors(df: pd.DataFrame) -> dict[str, float | None]:
    """Mean unsigned error, RMSE and n, over the rows that carry a reference."""
    ok = df.dropna(subset=["reference"])
    if ok.empty:
        return {"n_scored": 0, "mue": None, "rmse": None, "bias": None}
    e = ok["prediction"] - ok["reference"]
    return {
        "n_scored": len(ok),
        "mue": round(float(e.abs().mean()), 3),
        "rmse": round(float((e**2).mean() ** 0.5), 3),
        "bias": round(float(e.mean()), 3),
    }


def collect() -> dict[str, Any]:
    """One record per branch, with a block per level and per method inside it."""
    from mdbench.score import drop_superseded

    out: dict[str, Any] = {"branches": {}}
    for branch, levels in LADDER.items():
        path = ROOT / "results" / f"{branch}.parquet"
        block: dict[str, Any] = {"levels": {}, "has_results": path.exists()}
        df = drop_superseded(pd.read_parquet(path), branch) if path.exists() else pd.DataFrame()
        for level in levels:
            at = df[df["level"] == level] if len(df) else df
            methods = {}
            for name, g in at.groupby("method") if len(at) else []:
                methods[str(name)] = {
                    "n_rows": len(g),
                    "n_systems": int(g["system"].nunique()),
                    "observables": sorted(str(x) for x in g["observable"].dropna().unique()),
                    "units": next((str(u) for u in g["units"].dropna()), None),
                    "wall_clock_h": round(float(g["wall_clock_s"].fillna(0).sum()) / 3600.0, 3),
                    "median_uncertainty": (
                        round(float(g["uncertainty"].median()), 3)
                        if g["uncertainty"].notna().any()
                        else None
                    ),
                    **_errors(g),
                }
            block["levels"][level] = {"ran": bool(methods), "methods": methods}
        # Per-branch totals, so a branch page can state its own size without hardcoding it.
        block["totals"] = {
            "n_rows": len(df),
            "n_scored": int(df["reference"].notna().sum()) if len(df) else 0,
            "n_systems": int(df["system"].nunique()) if len(df) else 0,
            "n_levels_run": sum(1 for lv in block["levels"].values() if lv["ran"]),
            "compute_hours": (
                round(float(df["wall_clock_s"].fillna(0).sum()) / 3600.0, 1) if len(df) else 0.0
            ),
        }
        out["branches"][branch] = block
    rows, seconds = 0, 0.0
    for branch in LADDER:
        path = ROOT / "results" / f"{branch}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            rows += len(df)
            seconds += float(df["wall_clock_s"].fillna(0).sum())
    out["totals"] = {"rows": int(rows), "compute_hours": round(seconds / 3600.0, 1)}
    return out


if __name__ == "__main__":  # pragma: no cover
    data = collect()
    text = json.dumps(data, indent=1, sort_keys=True)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)
        print(f"{sys.argv[1]} {len(text) // 1024} KB")
    else:
        print(text)
