"""Cavity water (branch A, question 3): volumes, weights, system surgery, prepared inputs."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from mdbench import REPO_ROOT
from mdbench.branch_a import cavity
from mdbench.config import load_config
from mdbench.engines import cavity_water as cw

CONFIGS = REPO_ROOT / "configs"
T = 302.0


def test_flat_bottom_volume_matches_quadrature_and_hard_limit():
    r = np.linspace(0, 1.5, 200001)
    kt = cw.KB_KJ_MOL_K * T
    for k in (500.0, 5000.0):
        boltz = np.exp(-0.5 * k * np.clip(r - 0.5, 0, None) ** 2 / kt)
        quad = float(np.sum(4 * np.pi * r**2 * boltz) * (r[1] - r[0]))
        assert cw.flat_bottom_volume_nm3(0.5, k, T) == pytest.approx(quad, rel=1e-4)
    assert cw.flat_bottom_volume_nm3(0.5, 1e12, T) == pytest.approx(4 / 3 * math.pi / 8, rel=1e-3)


def test_ideal_gas_fills_the_sphere_like_a_poisson_distribution():
    """Non-interacting particles (both legs zero) must give Poisson occupancy."""
    vol, rho = 0.5, 3.0
    steps = [cw.step_log_weight(0, 0, vol, rho, n) for n in range(1, 13)]
    h = cw.hydration(steps, [0.0] * 12, n_draws=10)
    mu = rho * vol
    poisson = [math.exp(-mu) * mu**n / math.factorial(n) for n in range(13)]
    assert h["p_n"] == pytest.approx(poisson, abs=1e-6)
    assert h["shift_kT"] == pytest.approx(mu, abs=1e-6)  # -ln p_dry


def test_shift_is_zero_when_dry_and_grows_when_wet():
    dry = cw.hydration([-8.0, -8.0], [0.1, 0.1])
    assert dry["p_dry"] > 0.999 and 0 <= dry["shift_kT"] < 1e-3
    coop = cw.hydration([-3.0, 0.0, 2.0, 3.0], [0.3] * 4)  # unfavourable alone, stable as four
    assert coop["p_n"][4] > coop["p_n"][0] > coop["p_n"][1]
    assert coop["shift_kT_ci95"][0] < coop["shift_kT"] < coop["shift_kT_ci95"][1]


def test_wet_fraction_error_is_never_zero():
    assert cw.wet_fraction_sd([0, 0, 0]) > 0.1
    assert cw.wet_fraction_sd([1, 1, 1]) == pytest.approx(cw.wet_fraction_sd([0, 0, 0]))
    assert cw.count_changes([0, 1, 1, 3, 0]) == (3, 3)


def _energy(system, xyz):
    import openmm
    from openmm import unit

    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001),
                         openmm.Platform.getPlatformByName("Reference"))  # fmt: skip
    ctx.setPositions(xyz * unit.nanometer)
    return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole)  # fmt: skip


def test_delete_atoms_leaves_the_same_energy_function():
    """Vacuum complex minus benzene, against the bonded and pair terms of the protein alone."""
    import openmm

    from mdbench.branch_a.cb7_prep import read_system
    from mdbench.branch_a.ladder import prepared
    from mdbench.branch_c.adk import read_pdb

    cfg = load_config(CONFIGS / "a_t4l_l2_cavity_apo.yml")
    idx = json.loads(prepared(cfg, "t4l_benzene", "indices").read_text())
    full = read_system(prepared(cfg, "t4l_benzene", "vacuum_system"))
    xyz = np.array(read_pdb(prepared(cfg, "t4l_benzene", "vacuum_pdb"))
                   .getPositions(asNumpy=True)._value, float)  # fmt: skip
    apo = cw.delete_atoms(full, idx["guest"])
    assert apo.getNumParticles() == len(idx["host"])
    # Ghost benzene far away: its own internal energy is all that is left to subtract.
    far = xyz.copy()
    far[idx["guest"]] += 500.0
    lig = cw.delete_atoms(full, idx["host"])
    e = _energy(apo, xyz[idx["host"]]) + _energy(lig, xyz[idx["guest"]])
    assert e == pytest.approx(_energy(full, far), abs=0.5)
    with pytest.raises(ValueError, match="span"):
        cw.delete_atoms(full, idx["guest"][:3])
    assert isinstance(apo, openmm.System)


@pytest.mark.parametrize("n", [1, 4])
def test_waters_are_placed_inside_the_cavity_without_clashes(n):
    cfg = load_config(CONFIGS / "a_t4l_l2_cavity_apo.yml")
    r = cfg["cavity"]["radius_nm"]
    p = cavity.load_pocket(cfg, keep_ligand=False)
    n_atoms = p["system"].getNumParticles()
    assert n_atoms == p["topology"].getNumAtoms() == len(p["xyz"]) == 35139 - 12
    centre = p["xyz"][p["anchor"]].mean(0)
    ox = [w[0] for w in p["waters"]]
    assert np.min(np.linalg.norm(p["xyz"][ox] - centre, axis=1)) > r  # prepared dry
    xyz, moved = cavity.place(p, n, r)
    o = xyz[[w[0] for w in moved]]
    assert len(moved) == n and np.all(np.linalg.norm(o - centre, axis=1) < r)
    d = np.linalg.norm(o[:, None] - p["xyz"][p["solute"]][None], axis=2)
    assert d.min() >= 0.199
    for w in moved:  # moved as rigid bodies
        assert np.allclose(xyz[w] - xyz[w[0]], p["xyz"][w] - p["xyz"][w[0]])


def test_confinement_acts_only_outside_the_sphere():
    import openmm

    s = openmm.System()
    for _ in range(3):
        s.addParticle(1.0)
    s.setDefaultPeriodicBoxVectors([5, 0, 0], [0, 5, 0], [0, 0, 5])
    cw.confine(s, [0, 1], [2], 0.5, 1000.0)
    anchor = [[0, 0, 0], [0.2, 0, 0]]  # centroid at x = 0.1
    assert _energy(s, np.array([*anchor, [0.55, 0, 0]])) == pytest.approx(0.0)
    assert _energy(s, np.array([*anchor, [0.8, 0, 0]])) == pytest.approx(0.5 * 1000 * 0.2**2)


def test_water_step_signs_and_pool_config():
    c = load_config(CONFIGS / "a_t4l_l3_cavity_water2.yml")["cavity"]
    base = {"ddF_kT": 0.1, "dF_kT_first_half": 0.0, "dF_kT_second_half": 0.0, "round_trips": 1,
            "min_neighbour_overlap": 0.1, "wall_clock_s": 1.0, "gpu": "x"}  # fmt: skip
    legs = {"solvent": base | {"dF_kT": 10.0, "density_per_nm3": 33.0},
            "cavity": base | {"dF_kT": 4.0, "uninvited_fraction": 0.0}}  # fmt: skip
    r = cavity.water_step(legs, c, T)
    v = cw.flat_bottom_volume_nm3(c["radius_nm"], c["wall_kj_mol_nm2"], T)
    assert r["ln_step"] == pytest.approx(math.log(33.0 * v / 2) - 6.0)
    assert r["dG_kcal"] > 0  # held less tightly than in bulk: filling costs free energy
    pool = load_config(CONFIGS / "a_t4l_l3_cavity_shift.yml")["pool"]["source_configs"]
    cfgs = [load_config(REPO_ROOT / p) for p in pool]
    assert [x["cavity"]["n_waters"] for x in cfgs] == [1, 2, 3, 4]
    assert len({x["abfe"]["seed"] for x in cfgs}) == 4


def test_water_schedule_is_valid_for_both_legs():
    pytest.importorskip("openmmtools")
    from mdbench.engines import abfe

    c = load_config(CONFIGS / "a_t4l_l3_cavity_water1.yml")["abfe"]
    assert len(abfe.schedule(c, "cavity")["lambda_sterics"]) == 16
    assert abfe.schedule(c, "cavity") == abfe.schedule(c, "solvent")
