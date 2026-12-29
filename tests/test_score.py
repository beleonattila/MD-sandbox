"""Generic scorer: bootstrap CIs are stable under unrelated rows and paired across methods."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mdbench.score import paired_vs_null, score_frame


def _rows(method: str, preds, refs, systems):
    base = {"branch": "a", "level": "L1", "replicate": 0, "uncertainty": 0.5,
            "reference_source": "x", "wall_clock_s": 1.0, "gpu": "none",
            "code_version": "t", "config_hash": "h"}  # fmt: skip
    return [{**base, "method": method, "system": s, "prediction": p, "reference": r}
            for s, p, r in zip(systems, preds, refs, strict=True)]  # fmt: skip


def _ci(df, method):
    sc = score_frame(df, n_boot=200, seed=0)
    r = sc[(sc["scope"] == "across_systems") & (sc["method"] == method)].iloc[0]
    return r["spearman_lo"], r["spearman_hi"], r["rmse_lo"], r["rmse_hi"]


def test_ci_does_not_move_when_unrelated_rows_are_added():
    rng = np.random.default_rng(3)
    systems = [f"s{i}" for i in range(8)]
    ref = rng.normal(-8, 2, 8)
    a = pd.DataFrame(_rows("m_a", ref + rng.normal(0, 1, 8), ref, systems))
    other = pd.DataFrame(_rows("m_b", ref + rng.normal(0, 3, 8), ref, systems))
    extra = pd.DataFrame(_rows("m_c", [1.0, 2.0], [-5.0, -6.0], ["x1", "x2"]))
    alone = _ci(a, "m_a")
    assert _ci(pd.concat([other, a, extra], ignore_index=True), "m_a") == alone


def test_methods_on_the_same_systems_are_resampled_identically():
    systems = [f"s{i}" for i in range(6)]
    ref = [-4.0, -5.0, -6.0, -7.0, -8.0, -9.0]
    df = pd.DataFrame(_rows("m_a", ref, ref, systems) + _rows("m_b", ref, ref, systems))
    assert _ci(df, "m_a") == _ci(df, "m_b")


def test_paired_difference_from_null():
    systems = [f"s{i}" for i in range(12)]
    ref = np.linspace(-12.0, -4.0, 12)
    worst = pd.DataFrame(_rows("null", -ref, ref, systems) + _rows("good", ref, ref, systems))
    d = paired_vs_null(worst, "good", "null", n_boot=200)
    assert d["d_spearman"] == 2.0 and d["d_spearman_lo"] > 1.9
    assert d["d_pairwise"] == 1.0
    same = pd.DataFrame(_rows("null", ref, ref, systems) + _rows("twin", ref, ref, systems))
    d = paired_vs_null(same, "twin", "null", n_boot=200)
    assert d["d_spearman_lo"] == d["d_spearman_hi"] == 0.0


def test_paired_difference_uses_shared_systems_only():
    systems = [f"s{i}" for i in range(6)]
    ref = np.arange(6.0)
    df = pd.DataFrame(_rows("null", ref, ref, systems) + _rows("m", [5.0], [0.0], ["s0"]))
    assert np.isnan(paired_vs_null(df, "m", "null", n_boot=20)["d_spearman"])
    assert np.isnan(paired_vs_null(df, "absent", "null", n_boot=20)["d_spearman_lo"])
