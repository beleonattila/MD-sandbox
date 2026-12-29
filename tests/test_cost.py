"""Throttled runs: raw time in the row, full-speed time in scores and plots."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mdbench import cost


def _s(seconds: float, gpu: int | None) -> dict:
    return {"seconds": seconds, "alloc": None if gpu is None else {"gpu_pct": gpu}}


@pytest.mark.parametrize(
    ("history", "factor"),
    [
        ([], 1.0),
        ([_s(100, None), _s(50, 100)], 1.0),
        ([_s(100, 0)], 1.0),  # CPU-only job
        ([_s(100, 50)], 0.55),
        ([_s(100, 100), _s(100, 50)], 0.775),
    ],
)
def test_full_speed_factor(history, factor):
    assert cost.full_speed_factor(history) == pytest.approx(factor)


def test_only_throttled_runs_are_kept_and_scaled(isolated_results: Path):
    isolated_results.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {"config_hash": ["a", "b"], "code_version": ["v", "v"], "wall_clock_s": [100.0, 100.0]}
    )
    cost.record_sessions("c", "b", "v", [_s(100, None)])
    assert not cost.at_full_speed(df, "c")["cost_scaled"].any()
    cost.record_sessions("c", "a", "v", [_s(100, 50)])
    out = cost.at_full_speed(df, "c")
    assert out["wall_clock_s"].tolist() == pytest.approx([55.0, 100.0])
    assert out["cost_scaled"].tolist() == [True, False]
    assert df["wall_clock_s"].tolist() == [100.0, 100.0]


def test_branch_c_scores_against_the_measured_range():
    from mdbench.registry import get_scorer

    base = {"system": "ala2.pop.alphaR", "level": "L3", "replicate": 0, "wall_clock_s": 1.0}
    df = pd.DataFrame(
        [
            {**base, "method": "umbrella_mbar_phi", "prediction": 0.11, "uncertainty": 0.09},
            {**base, "method": "good", "prediction": 0.30, "uncertainty": 0.03},
            {**base, "system": "adk_apo_p_closed", "method": "x", "prediction": 0.0,
             "uncertainty": 0.1},
        ]
    )  # fmt: skip
    out = get_scorer("c")(df).set_index("method")
    assert set(out.index) == {"umbrella_mbar_phi", "good"}
    assert out.loc["good", "outside_by"] == pytest.approx(0.30 - 0.18)
    assert out.loc["good", "outside_in_sigma"] == pytest.approx(4.0)
    assert out.loc["umbrella_mbar_phi", "outside_by"] == 0.0
    assert out.loc["umbrella_mbar_phi", "superseded"] and not out.loc["good", "superseded"]


def test_branch_c_marks_rows_that_failed_their_convergence_checks():
    from mdbench.branch_c.score import NOT_CONVERGED, SUPERSEDED
    from mdbench.registry import get_scorer

    base = {"system": "ala2.pop.alphaR", "level": "L3", "replicate": 0, "wall_clock_s": 1.0,
            "prediction": 0.29, "uncertainty": 0.05}  # fmt: skip
    df = pd.DataFrame(
        [{**base, "method": m} for m in ("umbrella_mbar_phi_psi", "wtmetad_reweight")]
    )
    out = get_scorer("c")(df).set_index("method")
    assert "100 ps per window" in out.loc["umbrella_mbar_phi_psi", "not_converged"]
    assert not out.loc["wtmetad_reweight", "not_converged"]  # a method whose runs passed
    assert not set(NOT_CONVERGED) & set(SUPERSEDED)  # a row is one or the other


def test_borrowed_time_is_scaled_by_the_run_that_spent_it(isolated_results: Path, tmp_path: Path):
    """A row of 100 s own time on top of 900 s from another run, four throttling cases."""
    import json

    isolated_results.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"system": ["x"], "config_hash": ["h"], "code_version": ["v"],
                       "wall_clock_s": [1000.0]})  # fmt: skip
    for own, src, want in ((50, 100, 955.0), (100, 50, 595.0), (50, 50, 550.0), (100, 100, 1000.0)):
        rd, sd = tmp_path / f"run{own}-{src}", tmp_path / f"src{own}-{src}"
        rd.mkdir()
        sd.mkdir()
        (sd / "status.json").write_text(json.dumps({"history": [_s(900, src)]}))
        for _ in range(2):  # a resumed run declares it again; it must not count twice
            cost.borrow(rd, "x", 900.0, "c", sd, "srchash")
        cost._path("c").unlink(missing_ok=True)
        cost.record_sessions("c", "h", "v", [_s(100, own)], cost.read_borrowed(rd))
        assert cost.at_full_speed(df, "c")["wall_clock_s"].tolist() == pytest.approx([want])


def test_paused_umbrella_leaves_its_cost_to_the_cli():
    """The runner sees one session only; a wall_clock_s of its own would drop the others."""
    import inspect

    from mdbench.branch_c import ala2

    assert "perf_counter" not in inspect.getsource(ala2.run_l3_umbrella_2d)
