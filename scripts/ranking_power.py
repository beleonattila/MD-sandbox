"""How often could a method of a given accuracy beat the branch A null on ranking?

Simulates a method as reference + Gaussian error on the real ligand sets and counts how
often the paired-bootstrap 95% CI of (its Spearman rho - the null's) lies above zero.
Reads results/a.parquet and writes nothing. Takes about 25 s.

    PYTHONPATH=src micromamba run -n mdbench-md python scripts/ranking_power.py
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from mdbench.branch_a.common import NULL_METHOD
from mdbench.schema import read_results

ERRORS = (0.01, 0.5, 1.0, 1.5, 2.0, 3.0)  # sd of the simulated method's error, kcal/mol
N_TRIALS = N_BOOT = 1000


def spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman rho along the last axis (NaN where either input is constant)."""
    x, y = (rankdata(v, axis=-1) for v in (x, y))
    x, y = (v - v.mean(-1, keepdims=True) for v in (x, y))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x * y).sum(-1) / np.sqrt((x**2).sum(-1) * (y**2).sum(-1))


def power(
    ref: np.ndarray, null: np.ndarray, sd: float, rng: np.random.Generator
) -> tuple[float, float]:
    """Fraction of trials whose CI excludes zero, and the median rho of the method."""
    hits, rhos = 0, []
    for _ in range(N_TRIALS):
        pred = ref + rng.normal(0, sd, len(ref))
        i = rng.integers(0, len(ref), (N_BOOT, len(ref)))
        diff = spearman(pred[i], ref[i]) - spearman(null[i], ref[i])
        hits += np.nanpercentile(diff, 2.5) > 0
        rhos.append(spearman(pred, ref))
    return hits / N_TRIALS, float(np.median(rhos))


def main() -> None:
    df = read_results("a").to_pandas()
    df = df[df["method"] == NULL_METHOD].sort_values("system")
    rng = np.random.default_rng(11)
    for lib in ("cb7", "t4l"):
        g = df[df["system"].str.startswith(lib)]
        ref, null = g["reference"].to_numpy(), g["prediction"].to_numpy()
        print(f"{lib}: n = {len(g)}, reference range {np.ptp(ref):.1f} kcal/mol")
        for sd in ERRORS:
            p, rho = power(ref, null, sd, rng)
            print(f"  error sd {sd:4.2f}: beats the null in {p:.0%} of trials, rho {rho:.2f}")


if __name__ == "__main__":
    main()
