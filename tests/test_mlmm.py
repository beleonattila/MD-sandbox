"""L4 ML/MM correction: analysis, input checks, and the mixed system (mdbench-ml only)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from mdbench import REPO_ROOT, budget
from mdbench.branch_a import ladder
from mdbench.config import load_config
from mdbench.engines import mlmm
from mdbench.registry import get_runner, is_pausable

CONFIGS = REPO_ROOT / "configs"
KT = 0.0083144626 * 300.0


def gaussian_windows(mean_kt, sd_kt, lambdas, n, seed):
    """Exact samples of D (kJ/mol) per window if D is Gaussian at lambda = 0."""
    rng = np.random.default_rng(seed)
    return [KT * rng.normal(mean_kt - lam * sd_kt**2, sd_kt, n) for lam in lambdas]


def test_analyse_recovers_the_gaussian_free_energy_with_a_large_offset():
    lam = [0.0, 0.25, 0.5, 0.75, 1.0]
    r = mlmm.analyse(gaussian_windows(-2300.0, 2.0, lam, 2000, 0), lam, 300.0)
    exact = -2300.0 - 2.0**2 / 2
    assert r["dF_kT"] == pytest.approx(exact, abs=4 * r["ddF_kT"])
    assert 0 < r["ddF_kT"] < 0.1
    assert r["dF_kT_ti"] == pytest.approx(exact, abs=0.15)
    assert r["dF_kT_first_half"] == pytest.approx(r["dF_kT_second_half"], abs=0.3)
    assert r["min_neighbour_overlap"] > 0.1


def test_analyse_flags_missing_overlap():
    lam = [0.0, 1.0]
    r = mlmm.analyse(gaussian_windows(0.0, 7.0, lam, 500, 1), lam, 300.0)
    assert r["min_neighbour_overlap"] < 0.03


def test_combine_sign_and_uncertainty():
    leg = {"ddF_kT": 0.1, "min_neighbour_overlap": 0.2, "wall_clock_s": 5.0}
    legs = {
        "complex": {**leg, "dF_kT": 3.0, "dF_kT_ti": 3.0, "dF_kT_first_half": 2.9,
                    "dF_kT_second_half": 3.1},
        "solvent": {**leg, "dF_kT": 1.0, "dF_kT_ti": 1.0, "dF_kT_first_half": 1.0,
                    "dF_kT_second_half": 1.0},
    }  # fmt: skip
    r = mlmm.combine(legs, 300.0)
    kcal = KT / 4.184
    assert r["ddG_kcal"] == pytest.approx(2.0 * kcal)  # strain costs more bound: weaker binding
    assert r["sigma_kcal"] == pytest.approx(math.sqrt(0.1**2 + 0.1**2 + 0.1**2) * kcal)
    assert r["wall_clock_s"] == 10.0


def test_charged_ligands_and_unknown_potentials_are_refused():
    mlmm.check_potential("mace-off24-medium", 0)
    with pytest.raises(ValueError, match="charge"):
        mlmm.check_potential("mace-off24-medium", 1)
    with pytest.raises(ValueError, match="unknown"):
        mlmm.check_potential("nope", 0)


def test_runner_refuses_a_cationic_cb7_guest_before_sampling(tmp_path):
    cfg = load_config(CONFIGS / "a_t4l_l4_mlmm.yml")
    cb7 = load_config(CONFIGS / "a_cb7_l3_abfe_g23_dense.yml")
    cfg.update(system="cb7", cb7=cb7["cb7"])
    with pytest.raises(ValueError, match="net charge"):
        get_runner("a", "cb7", "L4", "mlmm_mace_off24m")(cfg, tmp_path)
    assert not list(tmp_path.iterdir())


def test_l3_result_from_run_dir_then_results_row_then_error(monkeypatch, tmp_path):
    from mdbench.config import config_hash
    from mdbench.schema import append_rows

    monkeypatch.setenv("MDBENCH_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr("mdbench.config.run_dir", lambda c: tmp_path / "run")
    rel, gid = "configs/a_t4l_l3_abfe_benzene.yml", "t4l_benzene"
    cfg = {"mlmm": {"l3_config": rel}}
    with pytest.raises(FileNotFoundError, match=rel):
        ladder.l3_result(cfg, gid)
    with pytest.raises(ValueError, match="does not run"):
        ladder.l3_result(cfg, "t4l_toluene")
    row = {"system": gid, "observable": "binding_free_energy", "units": "kcal/mol",
           "branch": "a", "level": "L3", "method": "abfe_hrex_mbar", "replicate": 0,
           "prediction": -5.0, "uncertainty": 0.3, "reference": None, "reference_source": None,
           "wall_clock_s": 9.0, "gpu": "x", "code_version": "t",
           "config_hash": config_hash(load_config(REPO_ROOT / rel))}  # fmt: skip
    append_rows("a", [{**row, "config_hash": "other", "prediction": 99.0}, row])
    assert ladder.l3_result(cfg, gid)["dG_kcal"] == -5.0
    out = tmp_path / "run" / gid
    out.mkdir(parents=True)
    r = {"dG_kcal": -5.1, "sigma_kcal": 0.2, "wall_clock_s": 8.0}
    (out / "abfe_result.json").write_text(json.dumps({"result": r}))
    assert ladder.l3_result(cfg, gid)["dG_kcal"] == -5.1  # the run directory comes first


def test_l4_configs_cover_every_t4l_ligand_and_name_its_l3_run():
    seen = []
    for p in sorted(CONFIGS.glob("a_t4l_l4_mlmm_*.yml")):
        c = load_config(p)
        assert is_pausable("a", c["system"], c["level"], c["method"])
        if c["mlmm"]["correction_only"]:
            continue
        (gid,) = ladder.guest_ids(c)
        assert ladder.guest_ids(load_config(REPO_ROOT / c["mlmm"]["l3_config"])) == [gid]
        mlmm.check_potential(
            c["mlmm"]["potential"],
            json.loads(ladder.prepared(c, gid, "indices").read_text())["guest_formal_charge"],
        )
        seen.append(gid)
    assert sorted(seen) == sorted(ladder.guest_ids(load_config(CONFIGS / "a_t4l_l0_null.yml")))


# --------------------------------------------------------------- needs openmm-ml (mdbench-ml)

MD = {"platform": "CPU", "cpu_threads": 2, "temperature_K": 300.0, "friction_per_ps": 5.0,
      "timestep_fs": 2.0, "pressure_bar": None, "seed": 5, "minimize": False}  # fmt: skip


def diatomic(r0, k):
    """A harmonic diatomic in vacuum: (system, topology, positions)."""
    import openmm
    from openmm import app, unit

    top = app.Topology()
    res = top.addResidue("LIG", top.addChain())
    s = openmm.System()
    for i in range(2):
        top.addAtom(f"C{i}", app.Element.getBySymbol("C"), res)
        s.addParticle(12.0)
    s.addForce(bond(r0, k))
    return s, top, np.array([[0, 0, 0], [r0, 0, 0]]) * unit.nanometer


def bond(r0, k):
    import openmm

    f = openmm.HarmonicBondForce()
    f.addBond(0, 1, r0, k)
    return f


def exact_df(a, b):
    """-ln(Z_b / Z_a) in kT for two harmonic bonds in 3D (r^2 volume element)."""
    r = np.linspace(1e-4, 0.6, 200001)

    def z(r0, k):
        return np.trapezoid(r**2 * np.exp(-0.5 * k * (r - r0) ** 2 / KT), r)

    return -math.log(z(*b) / z(*a))


MM_BOND, ML_BOND = (0.15, 20000.0), (0.16, 40000.0)
LEG_CFG = {"lambdas": [0.0, 0.25, 0.5, 0.75, 1.0], "equilibration_steps": 500,
           "steps_per_sample": 20, "samples_per_window": 1500,
           "checkpoint_samples": 100}  # fmt: skip


def test_run_leg_matches_the_exact_answer_for_a_diatomic(tmp_path):
    pytest.importorskip("openmmml")
    s, top, x = diatomic(*MM_BOND)
    r = mlmm.run_leg("solvent", s, top, x, [0, 1], [], bond(*ML_BOND), LEG_CFG, MD, tmp_path)
    sigma = math.hypot(r["ddF_kT"], (r["dF_kT_first_half"] - r["dF_kT_second_half"]) / 2)
    assert r["dF_kT"] == pytest.approx(exact_df(MM_BOND, ML_BOND), abs=4 * sigma)
    assert sigma < 0.1
    assert abs(r["mm_endpoint_error_kj_mol"]) < 1e-3


def test_run_leg_pauses_and_resumes(tmp_path):
    pytest.importorskip("openmmml")
    s, top, x = diatomic(*MM_BOND)
    cfg = {**LEG_CFG, "samples_per_window": 300, "lambdas": [0.0, 0.5, 1.0]}
    args = ("solvent", s, top, x, [0, 1], [], bond(*ML_BOND), cfg, MD, tmp_path)
    budget.start(0.0)
    try:
        with pytest.raises(budget.RunPaused):
            mlmm.run_leg(*args)
    finally:
        budget.stop()
    first = json.loads((tmp_path / "restart.json").read_text())
    assert first["window"] == 0 and first["n"] == 1
    kept = np.load(tmp_path / "window_00.npz")["D_kj"][0]
    r = mlmm.run_leg(*args)
    assert np.load(tmp_path / "window_00.npz")["D_kj"][0] == kept  # earlier samples are kept
    assert [len(np.load(tmp_path / f"window_{k:02d}.npz")["D_kj"]) for k in range(3)] == [300] * 3
    assert r["wall_clock_s"] > first["seconds"]


def test_mixed_system_keeps_the_mm_endpoint_and_the_ligand_whole():
    """Real solvated ligand; a harmonic bond stands in for the ML potential."""
    pytest.importorskip("openmmml")
    from mdbench.branch_a.cb7_prep import read_system
    from mdbench.branch_c.adk import read_pdb

    cfg = load_config(CONFIGS / "a_t4l_l4_mlmm_butylbenzene.yml")
    gid = "t4l_butylbenzene"
    lig = json.loads(ladder.prepared(cfg, gid, "indices").read_text())["solvent"]["guest"]
    pdb = read_pdb(ladder.prepared(cfg, gid, "solvent_pdb"))
    system = read_system(ladder.prepared(cfg, gid, "solvent_system"))
    mixed = mlmm.mixed_system(system, pdb.topology, lig, bond(0.14, 1000.0))
    assert mixed.getNumConstraints() == system.getNumConstraints()
    ctx = mlmm._context(mixed, MD, 1)
    ctx.setPeriodicBoxVectors(*pdb.topology.getPeriodicBoxVectors())
    ctx.setPositions(pdb.positions)
    assert abs(mlmm.mm_endpoint_error(system, ctx, MD)) < 0.5
    assert sorted(lig) in [sorted(m) for m in ctx.getMolecules()]
    # U is linear in lambda with slope D: the identity the analysis rests on.
    e = []
    for lam in (0.0, 0.5, 1.0):
        ctx.setParameter("lambda_interpolate", lam)
        e.append(mlmm._energy(ctx))
    d = mlmm.delta_kj(mlmm._cv(ctx.getSystem()), ctx)
    assert e[2] - e[0] == pytest.approx(d, abs=0.5)
    assert e[1] - e[0] == pytest.approx(d / 2, abs=0.5)


def test_mace_module_matches_the_mace_calculator():
    pytest.importorskip("mace")
    if not (Path.home() / ".cache/mace/MACE-OFF24_medium.model").exists():
        pytest.skip("MACE-OFF24(M) weights not downloaded")
    import copy

    import ase.build
    import torch
    from mace.calculators import MACECalculator

    model = mlmm.load_mace("mace-off24-medium")
    want = load_config(CONFIGS / "a_t4l_l4_mlmm.yml")["mlmm"]["weights_sha256"]
    assert mlmm.model_fingerprint(model) == want
    a = ase.build.molecule("C6H6")
    a.rattle(0.05, seed=1)
    a.calc = MACECalculator(models=[copy.deepcopy(model)], device="cpu", default_dtype="float64")
    n_before = 3  # the ligand does not start at index 0
    idx = list(range(n_before, n_before + len(a)))
    x = torch.tensor(np.vstack([np.full((n_before, 3), 9.0), a.positions / 10]), requires_grad=True)
    mod = mlmm.mace_module(model, a.numbers.tolist(), idx, "double")
    e = mod(x)
    e.backward()
    forces = -x.grad.numpy()
    assert np.allclose(forces[idx], a.get_forces() * mlmm.EV_KJ_MOL * 10, atol=1e-6)
    assert np.all(forces[:n_before] == 0)
    with pytest.raises(ValueError, match="no parameters"):
        mlmm.mace_module(model, [2], [0], "double")


def test_restart_file_survives_a_kill_while_it_is_written(tmp_path, monkeypatch):
    """restart.json must be replaced whole: a cut-short one blocks every later start."""
    import openmm

    system = openmm.System()
    system.addParticle(1.0)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001),
                         openmm.Platform.getPlatformByName("Reference"))  # fmt: skip
    ctx.setPositions([[0, 0, 0]])
    mlmm._save(tmp_path, 0, [1.0], [0.1], ctx, 1.0)
    write = type(tmp_path).write_text

    def cut(self, text, *a, **k):
        if "restart" in self.name:
            write(self, text[:5])
            raise KeyboardInterrupt
        return write(self, text, *a, **k)

    monkeypatch.setattr(type(tmp_path), "write_text", cut)
    with pytest.raises(KeyboardInterrupt):
        mlmm._save(tmp_path, 0, [1.0, 2.0], [0.1, 0.1], ctx, 2.0)
    assert json.loads((tmp_path / "restart.json").read_text())["n"] == 1
