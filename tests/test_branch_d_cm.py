"""Chorismate mutase preparation: the recorded build must stay the one that was checked."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

RECORD = Path(__file__).resolve().parents[1] / "systems/cm/build.yml"


@pytest.fixture(scope="module")
def built() -> dict:
    if not RECORD.exists():
        pytest.skip("chorismate mutase has not been built (configs/d_cm_build.yml)")
    return yaml.safe_load(RECORD.read_text())["system"]


def test_the_kept_unit_is_one_trimer(built: dict) -> None:
    assert built["chains_kept"] == ["A", "B", "C"]
    assert built["protein"]["n_chains"] == 3
    assert built["sites_left_empty"] == ["B201", "C202"]


def test_the_site_is_lined_by_two_chains(built: dict) -> None:
    """The point of the multi-chain work: one chain lining the site means the wrong unit."""
    contacts = built["interface_contacts_4A"]
    chains = {k.split(":")[0] for k in contacts}
    assert chains == {"A", "C"}, f"site lined by {chains}, expected both A and C"
    # The residues the survey named from the deposited structure, found again in the build.
    for residue in ("A:ARG7", "A:ARG90", "C:LYS60", "C:ARG63"):
        assert contacts[residue] < 4.0


def test_the_ligand_is_the_dianion(built: dict) -> None:
    """The deposited component is the neutral diacid; both carboxylates are deprotonated here."""
    assert built["ligand_formal_charge"] == -2
    assert built["ligand"]["n_heavy"] == 16
    assert built["ligand"]["resname"] == "TSA"
    assert built["ligand_smiles"].count("[O-]") == 2


def test_the_complex_is_neutral_and_was_solvated(built: dict) -> None:
    complex_leg = built["build"]["complex"]
    assert abs(complex_leg["net_charge_e"]) < 1e-3
    assert complex_leg["n_waters"] > 5000
    assert complex_leg["n_atoms"] == 32711
