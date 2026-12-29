"""Generic scoring of a branch's results against reference values.

For each (system, level, method) and for each (level, method) across systems, rows with a
non-null ``reference`` are scored. Metrics (``docs/GROUND_TRUTH.md``): Spearman ρ,
pairwise ranking accuracy, RMSE and MUE, each with a percentile bootstrap CI. Spearman
and pairwise accuracy need at least two reference points with distinct values.

Each group's bootstrap is seeded from ``seed`` and the systems it covers, so a group's CI
does not move when unrelated rows are added, and methods scored on the same systems are
resampled identically (a paired bootstrap, so their CIs are directly comparable).

A branch can override this by registering a scorer with
:func:`mdbench.registry.register_scorer`.
"""

from __future__ import annotations

import zlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from mdbench import REPO_ROOT
from mdbench.cost import at_full_speed
from mdbench.registry import get_scorer
from mdbench.schema import read_results

# (branch, method) -> why its rows are kept in results/ but neither scored nor plotted.
SUPERSEDED = {
    ("d", "static_crystal_field"): "missed charges in neighbouring cells; see "
    "static_crystal_field_pbc_horient",
    # Every L1 below took the hydrogen network as the preparation left it. That network is not
    # determined by the preparation: KSI's catalytic Tyr16 hydroxyl came out 57 kJ/mol above its
    # own minimum, which moved the wild-type field by 81 MV/cm and flipped its sign. Only the
    # ..._horient methods scan those angles, so only they are a defined quantity. See intent/D.
    ("d", "static_crystal_field_pbc"): "hydroxyl rotamer taken from the preparation; see "
    "static_crystal_field_pbc_horient",
    ("d", "static_crystal_field_pbc_dimer"): "hydroxyl rotamer taken from the preparation; see "
    "static_crystal_field_pbc_dimer_horient",
    ("d", "static_crystal_field_pbc_hrelax"): "local minimisation cannot cross a torsional "
    "barrier; see static_crystal_field_pbc_horient",
    ("d", "static_crystal_field_pbc_dimer_hrelax"): "local minimisation cannot cross a torsional "
    "barrier; see static_crystal_field_pbc_dimer_horient",
    # The ..._horient predictions stand, but their uncertainty was the spread of a truncated
    # lattice sum, which is a numerical artifact and not an error bar. The Ewald methods sum
    # the whole lattice and take the uncertainty from the hydrogen placement instead.
    ("d", "static_crystal_field_pbc_horient"): "cutoff truncation, and a truncation spread for "
    "an uncertainty; see static_crystal_field_ewald_horient",
    ("d", "static_crystal_field_pbc_dimer_horient"): "cutoff truncation, and a truncation spread "
    "for an uncertainty; see static_crystal_field_ewald_dimer_horient",
}


def drop_superseded(df: pd.DataFrame, branch: str) -> pd.DataFrame:
    """``df`` without the rows of superseded methods. Branch C lists its own in its table."""
    old = [m for b, m in SUPERSEDED if b == branch]
    return df[~df["method"].isin(old)]


def pairwise_accuracy(pred: np.ndarray, ref: np.ndarray) -> float:
    """Fraction of pairs (with distinct reference) ordered the same way as the reference."""
    good = total = 0
    for i, j in combinations(range(len(ref)), 2):
        dr = ref[i] - ref[j]
        if dr == 0:
            continue
        total += 1
        good += int(np.sign(pred[i] - pred[j]) == np.sign(dr))
    return good / total if total else float("nan")


def _metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    err = pred - ref
    out = {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mue": float(np.mean(np.abs(err))),
        "spearman": float("nan"),
        "pairwise": float("nan"),
    }
    if len(ref) >= 2 and np.ptp(ref) > 0 and np.ptp(pred) > 0:
        out["spearman"] = float(spearmanr(pred, ref).statistic)
        out["pairwise"] = pairwise_accuracy(pred, ref)
    return out


def paired_vs_null(
    df: pd.DataFrame, method: str, null: str, n_boot: int = 1000, seed: int = 0
) -> dict[str, float]:
    """Ranking of ``method`` minus ranking of ``null``, with a paired-bootstrap 95% CI.

    Both are scored on the same resampled systems (only systems that have both), so the CI
    is that of the difference. Two separate CIs that overlap do not answer this question.
    """
    out: dict[str, float] = {}
    ref = df.groupby("system")["reference"].first()
    pred = df.pivot_table(index="system", columns="method", values="prediction", aggfunc="mean")
    both = method in pred and null in pred
    pred = pred[[method, null]].dropna() if both else pred.iloc[:0]
    y = ref.reindex(pred.index).to_numpy(float)
    n = len(pred)
    key = zlib.crc32(("paired|" + "|".join(map(str, pred.index))).encode())
    rng = np.random.default_rng([seed, key])
    draws = [np.arange(n)] + [rng.integers(0, n, n) for _ in range(n_boot if n >= 3 else 0)]
    diffs: dict[str, list[float]] = {"spearman": [], "pairwise": []}
    for idx in draws:
        m, z = (_metrics(pred[c].to_numpy(float)[idx], y[idx]) if n else {} for c in (method, null))
        for k, v in diffs.items():
            v.append(m.get(k, np.nan) - z.get(k, np.nan))
    for k, v in diffs.items():
        boot = np.asarray(v[1:], float)
        boot = boot[np.isfinite(boot)]
        out[f"d_{k}"] = v[0]
        for tag, q in (("lo", 2.5), ("hi", 97.5)):
            out[f"d_{k}_{tag}"] = float(np.percentile(boot, q)) if boot.size else float("nan")
    return out


def score_frame(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Score a results DataFrame; one output row per group with point values and 95% CIs."""
    df = df[df["reference"].notna()]
    records = []
    groupings = {
        "per_system": ["system", "level", "method"],
        "across_systems": ["level", "method"],
    }
    for scope, keys in groupings.items():
        for gkey, g in df.groupby(keys, sort=True):
            if scope == "per_system":
                pred, ref = g["prediction"].to_numpy(float), g["reference"].to_numpy(float)
            else:
                # One point per system: mean over replicates.
                agg = g.groupby("system").agg(
                    prediction=("prediction", "mean"), reference=("reference", "first")
                )
                pred, ref = agg["prediction"].to_numpy(float), agg["reference"].to_numpy(float)
            point = _metrics(pred, ref)
            systems = "|".join(sorted(map(str, g["system"].unique())))
            key = zlib.crc32(f"{scope}|{systems}".encode())
            rng = np.random.default_rng([seed, key])
            boots: dict[str, list[float]] = {k: [] for k in point}
            n = len(pred)
            for _ in range(n_boot if n >= 2 else 0):
                idx = rng.integers(0, n, n)
                for k, v in _metrics(pred[idx], ref[idx]).items():
                    boots[k].append(v)
            rec: dict[str, object] = dict(zip(keys, np.atleast_1d(gkey), strict=True))
            rec.update(scope=scope, n=n, wall_clock_s=float(g["wall_clock_s"].sum()))
            for k, v in point.items():
                b = np.asarray(boots[k], float)
                b = b[np.isfinite(b)]
                rec[k] = v
                rec[f"{k}_lo"] = float(np.percentile(b, 2.5)) if b.size else float("nan")
                rec[f"{k}_hi"] = float(np.percentile(b, 97.5)) if b.size else float("nan")
            records.append(rec)
    return pd.DataFrame.from_records(records)


def score_branch(
    branch: str,
    n_boot: int = 1000,
    seed: int = 0,
    results_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Score ``results/<branch>.parquet`` and write ``reports/<branch>_scores.csv``."""
    df = at_full_speed(read_results(branch, results_dir).to_pandas(), branch, results_dir)
    df = drop_superseded(df, branch)
    scorer = get_scorer(branch) or score_frame
    scores = scorer(df, n_boot=n_boot, seed=seed)
    out_dir = reports_dir or (REPO_ROOT / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{branch}_scores.csv"
    scores.to_csv(path, index=False)
    return scores, path


__all__ = [
    "SUPERSEDED",
    "drop_superseded",
    "paired_vs_null",
    "pairwise_accuracy",
    "score_branch",
    "score_frame",
]
