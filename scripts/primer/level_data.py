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
    """Mean unsigned error, RMSE, bias, rank correlation and n, over rows carrying a reference.

    Rank correlation is here because a method can have a small error and still order the
    systems wrongly, and on branch A the two statistics disagree sharply - so a page that
    quoted only one of them would mislead whichever it quoted.
    """
    ok = df.dropna(subset=["reference"])
    if ok.empty:
        return {"n_scored": 0, "mue": None, "rmse": None, "bias": None, "spearman": None}
    e = ok["prediction"] - ok["reference"]
    spearman = None
    if len(ok) > 2 and ok["prediction"].nunique() > 1 and ok["reference"].nunique() > 1:
        spearman = round(float(ok["prediction"].corr(ok["reference"], method="spearman")), 3)
    return {
        "n_scored": len(ok),
        "mue": round(float(e.abs().mean()), 3),
        "rmse": round(float((e**2).mean() ** 0.5), 3),
        "bias": round(float(e.mean()), 3),
        "spearman": spearman,
    }


def _cb7_sets(df: pd.DataFrame) -> dict[str, Any]:
    """Branch A's CB7 guests split by series, for the one page that needs it.

    The twelve finished guests fall into two series whose aggregate hides them: set 1 spans a
    wide range of affinities and set 2 is four guests measured within about 1 kcal/mol of each
    other. Pooling them produces an error and a rank correlation that describe neither. This is
    deliberately branch-A-specific rather than a general grouping mechanism, because no other
    branch has series like these.
    """
    out: dict[str, Any] = {}
    cb7 = df[df["system"].str.startswith("cb7")].copy()
    if cb7.empty:
        return out
    cb7["series"] = cb7["system"].str.extract(r"cb7_(s\d)")[0]
    # The null ran on every guest; L3 has finished only some. Restricting the null to the
    # guests L3 has done keeps the two comparable - otherwise a page would set an eight-guest
    # number beside a twelve-guest one and call it a comparison.
    done = set(
        cb7[(cb7["level"] == "L3") & (cb7["method"] == "abfe_hrex_mbar")]["system"].unique()
    )
    for level, method in (("L3", "abfe_hrex_mbar"), ("L0", "null_heavy_atom_count")):
        at = cb7[(cb7["level"] == level) & (cb7["method"] == method)].dropna(subset=["reference"])
        at = at[at["system"].isin(done)]
        for series, g in at.groupby("series"):
            block = out.setdefault(str(series), {})
            stats = _errors(g)
            # What survives after this series' own mean offset is removed: the part of the
            # error that a single per-chemistry correction could not explain away.
            e = g["prediction"] - g["reference"]
            stats["residual_mue"] = round(float((e - e.mean()).abs().mean()), 3)
            stats["reference_span"] = round(float(g["reference"].max() - g["reference"].min()), 2)
            block[method] = stats
    return out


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
        if branch == "a" and len(df):
            block["cb7_sets"] = _cb7_sets(df)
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
