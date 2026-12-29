"""Branch E: the FreeSolv reference, the selection rule, and the two levels that run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
GT = REPO_ROOT / "data" / "experimental" / "hydration_free_energy.yml"


@pytest.fixture(scope="module")
def database():
    from mdbench.branch_e.hydration import load_database

    gt = yaml.safe_load(GT.read_text())
    path = REPO_ROOT / gt["data_file"]
    if not path.exists():
        pytest.skip("the FreeSolv database is not committed")
    return load_database(path)


def test_the_database_parses_and_is_the_expected_release(database):
    assert len(database) == 642, "FreeSolv v0.52 has 642 compounds"
    rec = next(r for r in database if r["id"] == "mobley_9534740")
    assert rec["expt"] == pytest.approx(-25.47)  # glucose, the most hydrated compound here
    assert rec["expt_unc"] == pytest.approx(0.22)
    assert rec["expt_ref"], "every compound must carry the DOI of its own measurement"


def test_the_selection_rule_is_deterministic_and_blind_to_results(database):
    """Re-running the rule must give the same compounds, in the same order, every time."""
    from mdbench.branch_e.hydration import select_compounds

    sel = {"n_compounds": 16, "min_heavy": 4, "max_heavy": 16, "max_uncertainty": 0.3}
    first = [r["id"] for r in select_compounds(database, sel)]
    second = [r["id"] for r in select_compounds(list(reversed(database)), sel)]
    assert first == second, "the rule must not depend on the order the database is read in"
    assert len(set(first)) == 16


def test_the_selection_respects_its_own_filters(database):
    from rdkit import Chem

    from mdbench.branch_e.hydration import select_compounds

    sel = {"n_compounds": 16, "min_heavy": 4, "max_heavy": 16, "max_uncertainty": 0.3}
    for rec in select_compounds(database, sel):
        mol = Chem.MolFromSmiles(rec["smiles"])
        assert Chem.GetFormalCharge(mol) == 0, f"{rec['id']} is not neutral"
        assert 4 <= mol.GetNumHeavyAtoms() <= 16
        assert rec["expt_unc"] <= 0.3


def test_the_selection_spans_the_range(database):
    """Stratified ranks, so the set must cover both signs of hydration free energy."""
    from mdbench.branch_e.hydration import select_compounds

    picked = select_compounds(database, {"n_compounds": 16})
    values = [r["expt"] for r in picked]
    assert min(values) < -20 and max(values) > 0, f"range is only {min(values)}..{max(values)}"
    assert values == sorted(values), "the rule returns them in order of measured value"


def test_implicit_solvation_is_negative_for_a_polar_solute_and_near_zero_for_an_alkane():
    """A sanity bound on the L1 engine: ethanol must be held by water, ethane barely."""
    pytest.importorskip("openff.toolkit")
    from mdbench.branch_e.hydration import implicit_solvation_kcal

    ethanol = implicit_solvation_kcal("CCO", "openff-2.3.0.offxml", 200)
    ethane = implicit_solvation_kcal("CC", "openff-2.3.0.offxml", 200)
    assert ethanol["dG_hydration_kcal_mol"] < -2.0
    assert abs(ethane["dG_hydration_kcal_mol"]) < 2.0
    assert ethanol["dG_hydration_kcal_mol"] < ethane["dG_hydration_kcal_mol"]


def test_l1_beats_the_null_on_the_committed_rows():
    """The claim branch E was built to make; it fails loudly if a rerun breaks it."""
    import pandas as pd

    parquet = REPO_ROOT / "results" / "e.parquet"
    if not parquet.exists():
        pytest.skip("branch E has not been run")
    df = pd.read_parquet(parquet)
    mue = {}
    for method, g in df.groupby("method"):
        mue[str(method)] = float((g["prediction"] - g["reference"]).abs().mean())
    assert "null_heavy_atom_count" in mue and "gbsa_obc2_single_conformer" in mue
    assert mue["gbsa_obc2_single_conformer"] < mue["null_heavy_atom_count"], mue
    assert df["reference"].notna().all(), "every branch E row must carry its measurement"
    assert np.isfinite(df["prediction"]).all()
