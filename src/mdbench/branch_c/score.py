"""Branch C scorer: ala2 basin populations against vibrational spectroscopy.

This tests the force field (ff14SB + TIP3P), not the sampling: converged methods agree with
each other and can all be equally far from experiment. The reference is a range, because
different spectroscopies disagree by more than any one of them claims
(``data/experimental/ala2_populations.yml``). Rows known to be flawed are listed and marked
``superseded`` so that a lucky number does not read as a good score.
"""

from __future__ import annotations

import math

import pandas as pd
import yaml

from mdbench import REPO_ROOT
from mdbench.registry import register_scorer

REFERENCE = REPO_ROOT / "data/experimental/ala2_populations.yml"
# method -> why its rows no longer count
SUPERSEDED = {
    "umbrella_mbar_phi": "psi not mixed inside the windows; see umbrella_mbar_phi_psi",
    "msm_deeptime": "error bar 2.6x too small; see msm_deeptime_trajboot",
}
# method -> which acceptance check it failed, from the run's own umbrella_summary.json.
# Kept here because runs/ is disposable and the rows are not. A method whose rows all pass
# is absent. Not the same as SUPERSEDED: these rows are the best of their kind so far.
NOT_CONVERGED = {
    "umbrella_mbar_phi_psi_long": (
        "500 ps per window: the two starts differ by 0.355 in basin population (limit 0.05) "
        "though each run's halves agree to 0.019; weakest overlap link 0.0003 (limit 0.015). "
        "k = 50 kJ/mol/rad2 is too weak to hold a window on this surface: the median window "
        "spends 48% of its time within one grid spacing of its assigned centre"
    ),
    "umbrella_mbar_phi_psi_soft": (
        "k = 12.5: starts differ by 0.305, weakest overlap link 0.0002. Softening the "
        "restraint to widen the windows made it worse, not better - the median window is "
        "within one spacing of its centre only 4% of the time. A converged grid needs "
        "k ~ 390 and ~61 windows per axis, about 62 h of MD; see intent/C"
    ),
    "umbrella_mbar_phi_psi": (
        "100 ps per window: starts differ by 0.073 and halves by 0.074 (limit 0.05), "
        "weakest overlap link 0.0023 (limit 0.015); see umbrella_mbar_phi_psi_long"
    ),
}


def alpha_range() -> tuple[float, float, float]:
    """Measured alphaR population: adopted value, and lowest and highest over all sources."""
    gt = yaml.safe_load(REFERENCE.read_text())
    values = [gt["published"][k]["alphaR"] for k in ("infrared", "raman")]
    for m in gt["other_measurements"]:
        v = m["populations"]["alphaR"]
        values += v if isinstance(v, list) else [v]
    return float(gt["basins"]["alphaR"]["value"]), min(values), max(values)


@register_scorer("c")
def score_c(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """alphaR population per method, and how far it lies outside the measured range."""
    value, low, high = alpha_range()
    d = df[df["system"] == "ala2.pop.alphaR"].sort_values(["level", "method"])
    out = d[["system", "level", "method", "replicate", "prediction", "uncertainty"]].copy()
    out["reference"], out["reference_low"], out["reference_high"] = value, low, high
    out["outside_by"] = [max(low - p, p - high, 0.0) for p in d["prediction"]]
    out["outside_in_sigma"] = [
        o / u if u > 0 else math.nan
        for o, u in zip(out["outside_by"], d["uncertainty"], strict=True)
    ]
    out["superseded"] = [SUPERSEDED.get(m, "") for m in d["method"]]
    out["not_converged"] = [NOT_CONVERGED.get(m, "") for m in d["method"]]
    out["wall_clock_s"] = d["wall_clock_s"]
    return out.reset_index(drop=True)


__all__ = ["NOT_CONVERGED", "SUPERSEDED", "alpha_range", "score_c"]
