"""Branch D: configs, the reference file's contract, row building, and the L0 null."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from mdbench import REPO_ROOT
from mdbench.branch_d import cm_prep, ksi
from mdbench.config import load_config
from mdbench.registry import get_runner
from mdbench.schema import validate_row

CONFIGS = REPO_ROOT / "configs"
RUN_CONFIGS = sorted(p for p in CONFIGS.glob("d_ksi_l*.yml"))
GT_PATH = REPO_ROOT / "data" / "experimental" / "ksi_field_vs_barrier.yml"


@pytest.fixture(scope="module")
def gt() -> dict:
    return yaml.safe_load(GT_PATH.read_text())


def test_every_run_config_loads_and_declares_branch_d():
    assert RUN_CONFIGS, "no d_ksi_l*.yml run configs found"
    for path in RUN_CONFIGS:
        cfg = load_config(path)
        assert cfg["branch"] == "d"
        assert cfg["system"] == "ksi"
        get_runner("d", "ksi", cfg["level"], cfg["method"])


@pytest.mark.parametrize("vid", ["WT", "Y16F"])
def test_l1_field_equals_a_brute_force_sum_over_neighbouring_cells(vid, tmp_path: Path):
    """The prepared boxes are rhombic dodecahedra; the raw coordinates miss 54 charges."""
    from openmm import unit

    from mdbench.engines import efield

    cfg = load_config(CONFIGS / "d_ksi_l1_static.yml")
    cfg["ksi"]["variants"] = [vid]
    got = get_runner("d", "ksi", "L1", cfg["method"])(cfg, tmp_path)[0]["prediction"]

    d = REPO_ROOT / "systems" / "ksi" / "prepared" / vid
    pdb = ksi.read_pdb(d / ksi.FILES["complex_pdb"])
    x = np.asarray(pdb.positions.value_in_unit(unit.angstrom))
    q = ksi.system_charges(d / ksi.FILES["complex_system"])
    guest, c, o = ksi.probe_indices(ksi._prep_record(cfg), d.parent, vid)
    box = efield.box_rows_A(pdb.topology.getPeriodicBoxVectors())
    assert not np.allclose(box, np.diag(np.diag(box)))
    n = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    others = np.setdiff1d(np.arange(len(x)), guest)
    images = (x[others][None] + (n @ box)[:, None]).reshape(-1, 3)
    mid = 0.5 * (x[c] + x[o])
    f = efield.coulomb_field(images, np.tile(q[others], len(n)), mid, cfg["field"]["cutoffs_A"][0])
    want = abs(f @ (x[o] - x[c]) / np.linalg.norm(x[o] - x[c]))
    assert got == pytest.approx(want, rel=1e-6)


def test_l2_field_does_not_depend_on_which_cell_a_molecule_is_stored_in(tmp_path: Path):
    """The trajectory writer wraps molecules one by one; the field must not notice."""
    import MDAnalysis as mda

    box = [40.0, 40.0, 40.0, 60.0, 60.0, 90.0]
    x = np.array([[1.0, 1.0, 1.0], [2.2, 1.0, 1.0], [5.0, 2.0, 1.5], [-3.0, 0.0, 2.0]])
    u = mda.Universe.empty(4, n_residues=3, atom_resindex=[0, 0, 1, 2], trajectory=True)
    u.add_TopologyAttr("name", ["C", "O", "NA", "CL"])
    u.add_TopologyAttr("resname", ["LIG", "NA", "CL"])
    q = np.array([0.5, -0.5, 1.0, -1.0])
    got = []
    for name, shift in (("whole", 0), ("wrapped", 1)):
        d = tmp_path / name
        d.mkdir()
        u.dimensions = box
        rows = u.trajectory.ts.triclinic_dimensions
        u.atoms.positions = x + shift * np.array([[0, 0, 0], [0, 0, 0], rows[2], -rows[0]])
        u.atoms.write(d / "topology.pdb")
        u.atoms.write(d / "traj.xtc")
        got.append(ksi.frame_fields(d, q, [0, 1], 0, 1, [12.0])["values"][0])
    assert abs(got[0]) > 1.0
    assert got[1] == pytest.approx(got[0], rel=1e-2)


def test_superseded_l1_rows_are_not_scored():
    import pandas as pd

    from mdbench.score import drop_superseded

    old = [
        "static_crystal_field",
        "static_crystal_field_pbc",
        "static_crystal_field_pbc_hrelax",
        "static_crystal_field_pbc_horient",
    ]
    df = pd.DataFrame({"method": [*old, "static_crystal_field_ewald_horient"]})
    assert drop_superseded(df, "d")["method"].tolist() == ["static_crystal_field_ewald_horient"]
    assert len(drop_superseded(df, "a")) == 5  # branch A has none of these


def test_reference_entries_are_either_verified_or_valueless(gt):
    """GROUND_TRUTH.md: a value without a verified DOI does not go in."""
    for vid, var in gt["variants"].items():
        has_value = var.get("field_magnitude_MV_cm") is not None
        assert has_value == bool(var.get("verified_on")), vid
        if has_value:
            assert var["field_uncertainty_MV_cm"] > 0
            assert abs(var["field_signed_MV_cm"]) == pytest.approx(
                var["field_magnitude_MV_cm"], rel=1e-9
            )


def test_wild_type_and_mutant_reference_values(gt):
    """The two values read in the source full text, pinned so an edit cannot drift them."""
    assert gt["variants"]["WT"]["field_magnitude_MV_cm"] == 144.0
    assert gt["variants"]["WT"]["barrier_kcal_mol"] == 11.5
    assert gt["variants"]["Y16F"]["field_magnitude_MV_cm"] == 60.0
    assert gt["doi"] == "10.1126/science.1259802"
    # The source states the Tyr16 hydrogen bond contributes the difference.
    wt = gt["variants"]["WT"]["field_magnitude_MV_cm"]
    diff = wt - gt["variants"]["Y16F"]["field_magnitude_MV_cm"]
    assert diff == pytest.approx(gt["derived"]["tyr16_hbond_field_contribution_MV_cm"], abs=1e-9)


def test_row_attaches_reference_only_when_verified(gt):
    verified = ksi.row(gt, "WT", 70.0, 5.0)
    assert verified["reference"] == 144.0
    assert "10.1126/science.1259802" in verified["reference_source"]
    unknown = ksi.row(dict(gt, variants={"X": {"description": "no value"}}), "X", 70.0, 5.0)
    assert unknown["reference"] is None
    assert unknown["reference_source"] is None


def test_selected_variants_defaults_to_verified_entries(gt):
    cfg = {"ksi": {}}
    assert ksi.selected_variants(cfg, gt) == ["WT", "Y16F"]
    assert ksi.selected_variants({"ksi": {"variants": ["Y16F"]}}, gt) == ["Y16F"]


def test_probe_indices_rejects_a_bond_outside_the_ligand(tmp_path: Path):
    (tmp_path / "V").mkdir()
    (tmp_path / "V" / "indices.json").write_text(json.dumps({"guest": [10, 11, 12]}))
    prep = {"variants": {"V": {"probe_bond_complex_indices": {"carbon": 10, "oxygen": 99}}}}
    with pytest.raises(ValueError, match="not ligand atoms"):
        ksi.probe_indices(prep, tmp_path, "V")
    prep["variants"]["V"]["probe_bond_complex_indices"]["oxygen"] = 11
    guest, c, o = ksi.probe_indices(prep, tmp_path, "V")
    assert (guest, c, o) == ([10, 11, 12], 10, 11)


def test_l0_null_predicts_the_water_field_for_every_variant(tmp_path: Path):
    cfg = load_config(CONFIGS / "d_ksi_l0_null.yml")
    rows = get_runner("d", "ksi", "L0", "null_bulk_water_field")(cfg, tmp_path)
    assert {r["system"] for r in rows} == {"ksi_WT", "ksi_Y16F"}
    for r in rows:
        assert r["prediction"] == 40.0  # the published bulk-water value; nothing is fitted
        assert r["uncertainty"] == pytest.approx(10.0)
        full = {
            "branch": "d", "level": "L0", "method": "null_bulk_water_field", "replicate": 0,
            "wall_clock_s": 1.0, "gpu": "none", "code_version": "test", "config_hash": "0" * 8,
            **r,
        }  # fmt: skip
        validate_row(full, "d")
    assert json.loads((tmp_path / "l0_null.json").read_text())["null_value_MV_cm"] == 40.0


def test_l0_null_is_not_fitted_to_the_references(tmp_path: Path):
    """Both variants get the same number, so the null cannot track the measured spread."""
    cfg = load_config(CONFIGS / "d_ksi_l0_null.yml")
    rows = get_runner("d", "ksi", "L0", "null_bulk_water_field")(cfg, tmp_path)
    assert len({r["prediction"] for r in rows}) == 1
    assert len({r["reference"] for r in rows}) == 2


def test_cm_survey_finds_interfacial_sites_in_a_synthetic_structure(tmp_path: Path):
    """Two chains either side of a het group: the site must be reported interfacial."""
    lines = []
    n = 0
    for chain, x0 in (("A", 0.0), ("B", 6.0)):
        for res in range(1, 60):
            n += 1
            lines.append(
                f"ATOM  {n:5d}  CA  ALA {chain}{res:4d}    "
                f"{x0:8.3f}{res * 0.5:8.3f}{0.0:8.3f}  1.00  0.00           C"
            )
    n += 1
    lines.append(
        f"HETATM{n:5d}  C1  TSA A 203    {3.0:8.3f}{5.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
    )
    pdb = tmp_path / "synthetic.pdb"
    pdb.write_text("\n".join(lines) + "\nEND\n")
    chains = cm_prep.chains_of(pdb)
    assert set(chains) == {"A", "B"}
    assert chains["A"]["n_protein_residues"] == 59
    sites = cm_prep.ligand_sites(pdb, "TSA", cutoff_A=4.5)
    assert len(sites) == 1
    assert sites[0]["chains_lining_site"] == ["A", "B"]
    assert sites[0]["interfacial"] is True
    assert cm_prep.residues_present(pdb, "A", [1, 90])["missing"] == [90]


def test_committed_cm_structures_have_an_interfacial_site():
    """Every chorismate mutase site is interfacial, which is why one chain was never enough."""
    survey = REPO_ROOT / "systems" / "cm" / "prep.yml"
    if not survey.exists():
        pytest.skip("run `python -m mdbench.branch_d.cm_prep configs/d_cm_prep.yml` first")
    rec = yaml.safe_load(survey.read_text())
    sites = rec["entries"]["2CHT"]["ligand_sites"]
    assert sites and all(s["interfacial"] for s in sites)
    # Built 2026-12-29, once prepare_protein could keep several chains; the survey records both
    # the former blocker and that no level can be scored until the reaction coordinate is chosen.
    assert rec["status"].startswith("built as the A/B/C trimer")
    assert "no CM row" in rec["status"]
    assert "kept a single chain" in rec["former_blocker"]


def test_field_magnitudes_are_physically_plausible():
    """A sanity bound an active-site field must satisfy; catches a units or box error.

    The orthorhombic-minimum-image bug produced 5300 MV/cm here. Any prediction far
    outside the range spanned by vacuum and the strongest measured enzyme field is wrong.
    """
    from mdbench.engines import efield

    pos = np.array([[0.0, 0.0, 0.0], [1.23, 0.0, 0.0], [3.0, 0.0, 0.0]])
    out = efield.bond_field(pos, np.array([0.5, -0.5, -0.5]), [0, 1], 0, 1)
    assert 1.0 < out["magnitude_MV_cm"] < 1000.0


def test_hydrogen_placement_is_seeded(tmp_path: Path):
    """OpenMM adds hydrogens at random offsets; without a seed two preparations differ."""
    import hashlib
    import random

    from mdbench.branch_a.t4l_prep import prepare_protein

    prep = yaml.safe_load((CONFIGS / "d_ksi_prep.yml").read_text())["prep"]
    raw = REPO_ROOT / prep["raw_pdb"]
    digest = []
    for i in range(2):
        random.seed(1)  # a caller's own seeding must not leak in
        out = tmp_path / f"p{i}.pdb"
        rec = prepare_protein(raw, prep["chains"], prep, out)
        digest.append(hashlib.sha256(out.read_bytes()).hexdigest())
    assert rec["hydrogen_seed"] == prep["hydrogen_seed"]
    assert digest[0] == digest[1]
    random.seed(1)
    other = prepare_protein(
        raw, prep["chains"], {**prep, "hydrogen_seed": None}, tmp_path / "u.pdb"
    )
    assert other["hydrogen_seed"] is None


def test_multi_chain_preparation_keeps_every_chain(tmp_path: Path):
    """The KSI dimer and the chorismate mutase trimer both need this."""
    from mdbench.branch_a.t4l_prep import prepare_protein

    prep = yaml.safe_load((CONFIGS / "d_ksi_prep.yml").read_text())["prep"]
    raw = REPO_ROOT / prep["raw_pdb"]
    one = prepare_protein(raw, ["B"], prep, tmp_path / "one.pdb")
    two = prepare_protein(raw, ["A", "B"], prep, tmp_path / "two.pdb")
    assert (one["n_chains"], two["n_chains"]) == (1, 2)
    assert two["n_residues"] > one["n_residues"]
    assert two["chains_kept"] == ["A", "B"]
    with pytest.raises(ValueError, match="distinct chains"):
        prepare_protein(raw, ["B", "B"], prep, tmp_path / "dup.pdb")


def test_polar_hydrogens_are_turned_to_the_lowest_energy_angle():
    """A hydroxyl H starting away from an acceptor must be turned towards it."""
    import openmm
    from openmm import app

    from mdbench.branch_d.ksi import orient_polar_hydrogens, rotatable_polar_hydrogens

    # Methanol-like OH next to a bare negative charge: C, O, H, then the acceptor.
    top = app.Topology()
    chain = top.addChain()
    res = top.addResidue("MOL", chain)
    el = [app.element.carbon, app.element.oxygen, app.element.hydrogen]
    a = [top.addAtom(n, e, res) for n, e in zip(("C", "O", "HO"), el, strict=True)]
    top.addBond(a[0], a[1])
    top.addBond(a[1], a[2])
    lig_res = top.addResidue("LIG", top.addChain())
    acc = top.addAtom("O1", app.element.oxygen, lig_res)
    system = openmm.System()
    for _ in range(4):
        system.addParticle(12.0)
    nb = openmm.NonbondedForce()
    for q in (0.1, -0.6, 0.4, -1.0):
        nb.addParticle(q, 0.3, 0.0)
    system.addForce(nb)
    # H starts pointing away from the acceptor, which sits beyond the oxygen.
    x = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [1.8, -0.95, 0.0], [3.2, 1.2, 0.0]])
    assert rotatable_polar_hydrogens(top, [int(acc.index)], 8.0) == [(2, 1, 0)]
    out, report = orient_polar_hydrogens(system, top, x, [int(acc.index)], within_A=8.0)
    assert (out[:2] == x[:2]).all() and (out[3] == x[3]).all()  # only the hydrogen moved
    before = np.linalg.norm(x[2] - x[3])
    assert np.linalg.norm(out[2] - out[3]) < before
    assert report[0]["gain_kj_mol"] > 0 and report[0]["atom"] == "HO"


def test_hydrogen_jitter_moves_only_hydrogens_and_is_seeded():
    """The L1 uncertainty comes from re-drawing this; it must be reproducible and local."""
    from openmm import app, unit

    from mdbench.branch_d.ksi import jitter_hydrogens

    top = app.Topology()
    res = top.addResidue("MOL", top.addChain())
    els = [app.element.carbon, app.element.hydrogen, app.element.oxygen, app.element.hydrogen]
    for name, el in zip(("C", "H1", "O", "HO"), els, strict=True):
        top.addAtom(name, el, res)
    x = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.4, 0.0], [0.9, 1.9, 0.0]])
    heavy = [a.index for a in top.atoms() if a.element.mass > 2 * unit.dalton]
    a = jitter_hydrogens(top, x, 1, 0.1)
    b = jitter_hydrogens(top, x, 1, 0.1)
    c = jitter_hydrogens(top, x, 2, 0.1)
    assert (a == b).all(), "same seed must give the same placement"
    assert not np.allclose(a, c), "a different seed must give a different placement"
    assert (a[heavy] == x[heavy]).all(), "heavy atoms must not move"
    moved = np.linalg.norm(a - x, axis=1)
    assert moved[1] > 0 and moved[3] > 0


def test_ewald_l1_rows_carry_the_placement_spread_not_a_cutoff_spread():
    """Branch D's L1 uncertainty used to be a truncation artifact; it is now physical."""
    import pandas as pd

    parquet = REPO_ROOT / "results" / "d.parquet"
    if not parquet.exists():
        pytest.skip("no branch D results yet")
    df = pd.read_parquet(parquet)
    ew = df[df.method.str.contains("ewald", na=False)]
    if ew.empty:
        pytest.skip("the Ewald L1 has not been run")
    # Wild type carries the Tyr16 hydroxyl, whose orientation is the thing L1 cannot fix;
    # Y16F has a phenylalanine with no hydroxyl, so its placement spread must be smaller.
    wt = ew[ew.system == "ksi_WT"].uncertainty.max()
    y16f = ew[ew.system == "ksi_Y16F"].uncertainty.max()
    assert wt > y16f, f"WT spread {wt} should exceed Y16F's {y16f}"
    assert (ew.uncertainty > 0).all()
