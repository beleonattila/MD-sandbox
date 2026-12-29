"""Free energy of switching a ligand from the force field to an ML potential (branch A, L4).

Runs in ``mdbench-ml``, neutral ligands only (:func:`check_potential`). The ligand's
*internal* energy (bonds, angles, torsions and intramolecular nonbonded terms) is replaced
by a machine-learned potential; everything else, including every ligand-environment
interaction, stays molecular mechanics ("mechanical embedding"). With::

    U(lambda) = U_rest + lambda * U_ML + (1 - lambda) * U_MM,internal

the correction to a classical binding free energy is::

    ddG = dF_complex(0 -> 1) - dF_solvent(0 -> 1)

so ``dG(ML/MM) = dG(MM) + ddG``. What this can and cannot change: it corrects the ligand's
conformational strain on binding. It does not touch the ligand's interaction with the host
or the water, so it cannot repair an error in those (for example missing polarisation).

Each lambda window is ordinary NPT MD. ``U`` is linear in lambda, so a sample enters the
free energy only through ``D = U_ML - U_MM,internal`` and the full reduced-potential matrix
is ``lambda_l * D / kT``: one number per sample is stored. MBAR combines the windows;
thermodynamic integration over the same samples is reported as a cross-check.

X-H constraints of the ligand are kept in both end states. The lambda = 0 state is therefore
exactly the classical system that the L3 free energy refers to (checked at every start).

The mixed system is built by openmm-ml. The MACE module here replaces openmm-ml's own MACE
interface, which needs NNPOps: no build of it exists for the pytorch that OpenMM 8.4
requires, and for a molecule of ligand size a full pair list is all that is needed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mdbench import budget, progress
from mdbench.engines.abfe import KB_KJ_MOL_K, KCAL_PER_KJ, mbar_from_u_kln

log = logging.getLogger(__name__)

EV_KJ_MOL = 96.48533212
OFF24_URL = (
    "https://github.com/ACEsuit/mace-off/blob/main/mace_off24/MACE-OFF24_medium.model?raw=true"
)
# name -> argument of mace.calculators.foundations_models.mace_off. Neutral molecules only.
# MACE-OMOL-0 does take a charge, but mace-torch 0.3.17 cannot compile it to TorchScript
# (GenericJointEmbedding), which openmm-torch needs (tried 2026-12-29).
MACE_MODELS: dict[str, str] = {
    "mace-off24-medium": OFF24_URL,
}


def check_potential(potential: str, charge: int) -> None:
    """Refuse an unknown potential, or a charged ligand.

    MACE-OFF takes only elements and positions. Given a cation it returns a number for some
    neutral reading of the geometry, without any warning.
    """
    if potential not in MACE_MODELS:
        raise ValueError(f"unknown ML potential {potential!r}; known: {sorted(MACE_MODELS)}")
    if charge != 0:
        raise ValueError(
            f"{potential} does not take a net charge and the ligand has charge {charge:+d}; "
            "no charge-aware potential runs in mdbench-ml yet"
        )


# ----------------------------------------------------------------------- potential


def load_mace(potential: str) -> Any:
    """The raw MACE model on the CPU (downloaded to ``~/.cache/mace`` on first use)."""
    from mace.calculators.foundations_models import mace_off

    return mace_off(model=MACE_MODELS[potential], device="cpu", return_raw_model=True)


def model_fingerprint(model: Any) -> str:
    """sha256 over the parameters and buffers, recorded so a changed download is noticed."""
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def mace_module(model: Any, numbers: Sequence[int], indices: Sequence[int], precision: str) -> Any:
    """TorchScript module: OpenMM positions (nm) -> MACE interaction energy (kJ/mol).

    ``indices`` select the ligand from the positions of the whole system. Interaction energy
    (atomic reference energies removed) keeps the numbers small; the constant cancels
    between the two legs either way.
    """
    import torch
    from e3nn.util import jit

    dtype = {"single": torch.float32, "double": torch.float64}[precision]
    table = [int(z) for z in model.atomic_numbers]
    missing = sorted(set(numbers) - set(table))
    if missing:
        raise ValueError(f"the ML potential has no parameters for elements {missing}")
    n = len(numbers)
    onehot = torch.zeros((n, len(table)), dtype=dtype)
    for i, z in enumerate(numbers):
        onehot[i, table.index(int(z))] = 1.0
    pairs = torch.tensor([[i, j] for i in range(n) for j in range(n) if i != j]).T
    r_max = float(model.r_max)

    class Ligand(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = jit.compile(model.to(dtype))
            self.r_max = r_max
            self.scale = EV_KJ_MOL
            self.register_buffer("indices", torch.tensor(list(indices), dtype=torch.long))
            self.register_buffer("pairs", pairs)
            self.register_buffer("node_attrs", onehot)
            self.register_buffer("ptr", torch.tensor([0, n], dtype=torch.long))
            self.register_buffer("batch", torch.zeros(n, dtype=torch.long))
            self.register_buffer("cell", torch.zeros((3, 3), dtype=dtype))
            self.register_buffer("pbc", torch.tensor([False, False, False]))
            self.register_buffer("head", torch.zeros(1, dtype=torch.long))

        def forward(self, positions: torch.Tensor) -> torch.Tensor:
            x = positions[self.indices].to(self.node_attrs.dtype) * 10.0
            d = torch.linalg.norm(x[self.pairs[0]] - x[self.pairs[1]], dim=1)
            edges = self.pairs[:, d < self.r_max]
            shifts = torch.zeros((edges.shape[1], 3), dtype=x.dtype, device=x.device)
            out = self.model(
                {
                    "ptr": self.ptr,
                    "node_attrs": self.node_attrs,
                    "batch": self.batch,
                    "pbc": self.pbc,
                    "positions": x,
                    "edge_index": edges,
                    "shifts": shifts,
                    "unit_shifts": shifts,
                    "cell": self.cell,
                    "head": self.head,
                },
                compute_force=False,
            )
            e = out["interaction_energy"]
            assert e is not None
            return e.sum() * self.scale

    return torch.jit.script(Ligand())


def mace_force(potential: str, numbers: Sequence[int], indices: Sequence[int], charge: int,
               precision: str, weights_sha256: str | None = None,
               ) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    """(TorchForce, provenance) for a ligand; the force depends only on ``indices``.

    ``weights_sha256`` (from the config) must match the loaded model: the file is fetched
    from a branch of a repository, not from a fixed release.
    """
    import openmmtorch

    check_potential(potential, charge)
    model = load_mace(potential)
    info = {"potential": potential, "sha256_weights": model_fingerprint(model),
            "r_max_A": float(model.r_max), "precision": precision}  # fmt: skip
    if weights_sha256 and info["sha256_weights"] != weights_sha256:
        raise ValueError(f"{potential}: weights {info['sha256_weights']} are not the configured "
                         f"{weights_sha256}")  # fmt: skip
    return openmmtorch.TorchForce(mace_module(model, numbers, indices, precision)), info


# -------------------------------------------------------------------- mixed system


def mixed_system(system: Any, topology: Any, ligand: Sequence[int], ml_force: Any) -> Any:
    """``system`` with the ligand's internal energy interpolated to ``ml_force``.

    The context parameter ``lambda_interpolate`` runs from 0 (force field) to 1 (ML).
    Taking the bonded terms out of the main system would make OpenMM treat each ligand atom
    as a molecule of its own, so that the barostat scales them apart and periodic wrapping
    may split them. Zero-strength bonds keep the ligand one molecule.
    """
    import copy

    import openmm
    from openmmml import MLPotential
    from openmmml.mlpotential import MLPotentialImpl, MLPotentialImplFactory

    class Impl(MLPotentialImpl):
        def addForces(self, topology, system, atoms, forceGroup, **args):
            system.addForce(copy.deepcopy(ml_force))  # addForce takes ownership

    class Factory(MLPotentialImplFactory):
        def createImpl(self, name, **args):
            return Impl()

    MLPotential.registerImplFactory("mdbench-ligand", Factory())
    lig = [int(i) for i in ligand]
    out = MLPotential("mdbench-ligand").createMixedSystem(
        topology, system, lig, removeConstraints=False, interpolate=True
    )
    tie = openmm.HarmonicBondForce()
    tie.setName("ligand connectivity (zero strength)")
    for i in lig[1:]:
        tie.addBond(lig[0], i, 0.1, 0.0)
    out.addForce(tie)
    return out


def _cv(system: Any) -> Any:
    import openmm

    found = [f for f in system.getForces() if isinstance(f, openmm.CustomCVForce)]
    if len(found) != 1:
        raise ValueError(f"expected one CustomCVForce, found {len(found)}")
    return found[0]


def delta_kj(cv: Any, context: Any) -> float:
    """D = U_ML - U_MM,internal of the ligand (kJ/mol) at the context's positions."""
    vals = cv.getCollectiveVariableValues(context)
    names = [cv.getCollectiveVariableName(i) for i in range(cv.getNumCollectiveVariables())]
    return float(sum(v if n.startswith("ml") else -v for n, v in zip(names, vals, strict=True)))


# ------------------------------------------------------------------------ sampling


def _context(system: Any, md: Mapping[str, Any], seed: int, barostat: bool = True) -> Any:
    import copy

    import openmm
    from openmm import unit

    from mdbench.engines.md import _platform_properties, make_integrator

    system = copy.deepcopy(system)
    if barostat and md.get("pressure_bar") is not None:
        b = openmm.MonteCarloBarostat(float(md["pressure_bar"]) * unit.bar,
                                      float(md["temperature_K"]) * unit.kelvin,
                                      int(md.get("barostat_interval", 25)))  # fmt: skip
        b.setRandomNumberSeed(int(seed))
        system.addForce(b)
    name = str(md.get("platform", "CUDA"))
    return openmm.Context(system, make_integrator({**md, "seed": int(seed)}),
                          openmm.Platform.getPlatformByName(name),
                          _platform_properties(name, md))  # fmt: skip


def _energy(ctx: Any) -> float:
    from openmm import unit

    return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def mm_endpoint_error(system: Any, ctx: Any, md: Mapping[str, Any]) -> float:
    """U(lambda = 0) of the mixed system minus the original system's energy (kJ/mol)."""
    st = ctx.getState(getPositions=True)
    ref = _context(system, md, 1, barostat=False)
    ref.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
    ref.setPositions(st.getPositions())
    old = ctx.getParameter("lambda_interpolate")
    ctx.setParameter("lambda_interpolate", 0.0)
    err = _energy(ctx) - _energy(ref)
    ctx.setParameter("lambda_interpolate", old)
    del ref
    return err


def _save(out: Path, k: int, d: Sequence[float], dist: Sequence[float], ctx: Any,
          seconds: float) -> None:  # fmt: skip
    """Restart point: the window's samples so far and the full dynamical state."""
    import openmm

    st = ctx.getState(getPositions=True, getVelocities=True)
    tmp = out / ".state.tmp"
    tmp.write_text(openmm.XmlSerializer.serialize(st))
    np.savez(out / ".window.tmp.npz", D_kj=np.asarray(d), com_dist_nm=np.asarray(dist))
    (out / ".window.tmp.npz").replace(out / f"window_{k:02d}.npz")
    tmp.replace(out / "state.xml")
    tmp = out / ".restart.tmp"
    tmp.write_text(json.dumps({"window": k, "n": len(d), "seconds": seconds}))
    tmp.replace(out / "restart.json")


def _anchor_distance(ctx: Any, ligand: Sequence[int], anchor: Sequence[int]) -> float:
    """Ligand centre to pocket centre, nearest periodic image (nm)."""
    from openmm import unit

    from mdbench.branch_a.ladder import min_image

    st = ctx.getState(getPositions=True)
    x = np.array(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    box = np.array(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
    return float(np.linalg.norm(min_image(x[list(ligand)].mean(0) - x[list(anchor)].mean(0), box)))


def _minimized(system: Any, positions: Any, box: Any, md: Mapping[str, Any]) -> Any:
    """Positions minimised in the classical system: the lambda = 0 state, without ML cost."""
    import openmm

    ctx = _context(system, md, 1, barostat=False)
    if box is not None:
        ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(positions)
    openmm.LocalEnergyMinimizer.minimize(
        ctx, float(md.get("minimize_tolerance_kj_mol_nm", 10.0)),
        int(md.get("minimize_max_iterations", 0)),
    )  # fmt: skip
    return ctx.getState(getPositions=True).getPositions()


def run_leg(
    leg: str,
    system: Any,
    topology: Any,
    positions: Any,
    ligand: Sequence[int],
    anchor: Sequence[int],
    ml_force: Any,
    cfg: Mapping[str, Any],
    md: Mapping[str, Any],
    out: Path,
) -> dict[str, Any]:
    """Sample every lambda window of one leg in sequence and analyse it.

    Windows chain: each starts from the last frame of the one before and is equilibrated for
    ``equilibration_steps``. Stops on :mod:`mdbench.budget` between samples; running again
    continues from the stored state (the random stream differs, the statistics do not).
    ``anchor`` atoms define the pocket centre for the "did the ligand stay" diagnostic.
    """
    from openmm import unit

    from mdbench.engines.md import device_name

    out.mkdir(parents=True, exist_ok=True)
    lam = [float(x) for x in cfg["lambdas"]]
    if lam[0] != 0.0 or lam[-1] != 1.0 or np.any(np.diff(lam) <= 0):
        raise ValueError(f"{leg}: lambdas must rise from 0 to 1")
    n_samp = int(cfg["samples_per_window"])
    stride = int(cfg["steps_per_sample"])
    chk = max(1, int(cfg.get("checkpoint_samples", 100)))
    t0 = time.perf_counter()
    progress.phase("setup")

    k0, d, dist, prior = 0, [], [], 0.0
    restart = out / "restart.json"
    r = json.loads(restart.read_text()) if restart.exists() else None
    session_seed = int(md.get("seed") or 1)
    if r:
        k0, prior = int(r["window"]), float(r["seconds"])
        z = np.load(out / f"window_{k0:02d}.npz")
        d, dist = z["D_kj"][: r["n"]].tolist(), z["com_dist_nm"][: r["n"]].tolist()
        session_seed += 1000 * k0 + int(r["n"]) + 1
    mixed = mixed_system(system, topology, ligand, ml_force)
    ctx = _context(mixed, md, session_seed)
    cv = _cv(ctx.getSystem())
    ctx.setParameter("lambda_interpolate", lam[k0])
    if r:
        import openmm

        st = openmm.XmlSerializer.deserialize((out / "state.xml").read_text())
        ctx.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
        ctx.setPositions(st.getPositions())
        ctx.setVelocities(st.getVelocities())
    else:
        box = topology.getPeriodicBoxVectors()
        if box is not None:
            ctx.setPeriodicBoxVectors(*box)
        if md.get("minimize", True):
            positions = _minimized(system, positions, box, md)
        ctx.setPositions(positions)
        ctx.setVelocitiesToTemperature(float(md["temperature_K"]) * unit.kelvin, session_seed)
    endpoint = mm_endpoint_error(system, ctx, md)
    tol = float(cfg.get("endpoint_tolerance_kj_mol", 1.0))
    if abs(endpoint) > tol:
        raise RuntimeError(f"{leg}: U(lambda=0) differs from the MM system by {endpoint:.3f} "
                           f"kJ/mol (tolerance {tol})")  # fmt: skip
    integ = ctx.getIntegrator()
    progress.phase("production")
    steps, t_md = 0, 0.0
    for k in range(k0, len(lam)):
        ctx.setParameter("lambda_interpolate", lam[k])
        if not d:
            integ.step(int(cfg["equilibration_steps"]))
        while len(d) < n_samp:
            t1 = time.perf_counter()
            integ.step(stride)
            d.append(delta_kj(cv, ctx))
            t_md += time.perf_counter() - t1
            steps += stride
            if not math.isfinite(d[-1]):
                raise RuntimeError(f"{leg} window {k}: non-finite energy difference")
            if anchor:
                dist.append(_anchor_distance(ctx, ligand, anchor))
            else:
                dist.append(0.0)
            stop = budget.stop_requested()
            if len(d) % chk == 0 or stop or len(d) == n_samp:
                _save(out, k, d, dist, ctx, prior + time.perf_counter() - t0)
            progress.update(k * n_samp + len(d), len(lam) * n_samp, "samples",
                            checkpoint=k * n_samp + len(d) - len(d) % chk)  # fmt: skip
            if stop and not (k == len(lam) - 1 and len(d) == n_samp):
                raise budget.RunPaused(f"{leg}: window {k + 1}/{len(lam)}, {len(d)}/{n_samp}")
        d, dist = [], []
    gpu = device_name(ctx)
    del ctx, integ
    progress.phase("analysis")
    samples, dists = [], []
    for k in range(len(lam)):
        z = np.load(out / f"window_{k:02d}.npz")
        samples.append(z["D_kj"])
        dists.append(z["com_dist_nm"])
    res = analyse(samples, lam, float(md["temperature_K"]))
    res.update(
        leg=leg,
        mm_endpoint_error_kj_mol=endpoint,
        com_dist_max_nm=float(max(x.max() for x in dists)),
        com_dist_mean_nm=[float(x.mean()) for x in dists],
        ms_per_step=1000.0 * t_md / steps if steps else None,
        gpu=gpu,
        wall_clock_s=prior + time.perf_counter() - t0,
    )
    return res


# ------------------------------------------------------------------------ analysis


def _mbar(samples: Sequence[np.ndarray], lam: Sequence[float], beta: float, shift: float,
          gs: Sequence[float]) -> tuple[float, float, np.ndarray, list[int]]:  # fmt: skip
    sub = [x[:: max(1, math.ceil(g))] for x, g in zip(samples, gs, strict=True)]
    n_k = np.array([len(x) for x in sub])
    u = np.zeros((len(lam), len(lam), int(n_k.max())))
    for i, x in enumerate(sub):
        u[i, :, : len(x)] = beta * np.outer(lam, x - shift)
    f, sf, ov = mbar_from_u_kln(u, n_k)
    return f, sf, ov, n_k.tolist()


def analyse(
    samples: Sequence[np.ndarray], lambdas: Sequence[float], temperature_k: float
) -> dict[str, Any]:
    """dF(0 -> 1) in kT from the per-window ``D`` samples (kJ/mol), with diagnostics."""
    from pymbar import timeseries

    beta = 1.0 / (KB_KJ_MOL_K * temperature_k)
    samples = [np.asarray(x, float) for x in samples]
    shift = float(np.concatenate(samples).mean())  # D is ~1e3-1e4 kJ/mol; keep MBAR small
    gs = [float(timeseries.statistical_inefficiency(x)) if np.ptp(x) > 0 else 1.0 for x in samples]
    f, sf, ov, n_k = _mbar(samples, lambdas, beta, shift, gs)
    halves = []
    for part in (0, 1):
        cut = [x[: len(x) // 2] if part == 0 else x[len(x) // 2 :] for x in samples]
        halves.append(_mbar(cut, lambdas, beta, shift, gs)[0] + beta * shift)
    means = np.array([x.mean() for x in samples])
    neighbour = [float(ov[i, i + 1]) for i in range(len(ov) - 1)]
    return {
        "dF_kT": f + beta * shift,
        "ddF_kT": sf,
        "dF_kT_first_half": halves[0],
        "dF_kT_second_half": halves[1],
        "dF_kT_ti": float(np.trapezoid(beta * means, lambdas)),
        "lambdas": [float(x) for x in lambdas],
        "D_mean_kj_mol": means.tolist(),
        "D_sd_kT": [float(beta * x.std(ddof=1)) for x in samples],
        "statistical_inefficiency": gs,
        "n_samples_per_state": n_k,
        "neighbour_overlap": neighbour,
        "min_neighbour_overlap": min(neighbour),
    }


def combine(legs: Mapping[str, Mapping[str, Any]], temperature_k: float) -> dict[str, Any]:
    """ddG = dF_complex - dF_solvent (kcal/mol).

    As at L3, a leg's sd is the MBAR sd and half the first/second-half difference in
    quadrature, because MBAR alone cannot see slow, unsampled motion.
    """
    kt = KB_KJ_MOL_K * temperature_k * KCAL_PER_KJ
    sig = {k: math.hypot(r["ddF_kT"], (r["dF_kT_first_half"] - r["dF_kT_second_half"]) / 2.0)
           for k, r in legs.items()}  # fmt: skip
    return {
        "ddG_kcal": (legs["complex"]["dF_kT"] - legs["solvent"]["dF_kT"]) * kt,
        "sigma_kcal": math.hypot(*sig.values()) * kt,
        "ddG_ti_kcal": (legs["complex"]["dF_kT_ti"] - legs["solvent"]["dF_kT_ti"]) * kt,
        "leg_sigma_kT": sig,
        "min_neighbour_overlap": min(r["min_neighbour_overlap"] for r in legs.values()),
        "wall_clock_s": sum(r["wall_clock_s"] for r in legs.values()),
    }


__all__ = [
    "MACE_MODELS",
    "analyse",
    "check_potential",
    "combine",
    "delta_kj",
    "mace_force",
    "mace_module",
    "mixed_system",
    "mm_endpoint_error",
    "run_leg",
]
