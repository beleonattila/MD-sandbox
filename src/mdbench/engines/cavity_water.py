"""Water in a buried cavity: system surgery, occupancy counting and hydration statistics.

The question is what a binding free energy silently assumes about the *empty* pocket. Let
``w_N`` be the statistical weight of ``N`` waters inside a sphere that covers the cavity,
relative to the dry cavity (``w_0 = 1``). One more water changes the weight by::

    w_N / w_(N-1) = (rho V_r / N) exp(dF_cav,N - dF_bulk)

``dF_cav,N`` (kT) is the free energy of decoupling the N-th water in the cavity while the
other ``N - 1`` stay, with every one of the N waters confined to the sphere by a
flat-bottom restraint that is on in all states; ``dF_bulk`` decouples a water in bulk;
``V_r`` is the volume the restraint leaves to a ghost water, ``rho`` the bulk number
density and ``1 / N`` accounts for the waters being indistinguishable.

A binding calculation whose empty pocket stays dry gives ``dG_dry``. The equilibrium
apo state is more stable than its dry part by ``-kT ln(sum w)``, so::

    dG_bind = dG_dry + kT ln(sum_N w_N) = dG_dry - kT ln p_dry

The shift is never negative, and it does not depend on the ligand as long as the bound
state holds no water in the sphere: it can move absolute values, not a ranking.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

KB_KJ_MOL_K = 0.0083144626


def flat_bottom_volume_nm3(
    radius_nm: float, spring_kj_mol_nm2: float, temperature_k: float
) -> float:
    """Volume (nm^3) open to a non-interacting particle in the flat-bottom sphere."""
    kt = KB_KJ_MOL_K * temperature_k
    s = math.sqrt(kt / spring_kj_mol_nm2)  # width of the harmonic wall
    r = float(radius_nm)
    # int_0^inf (r + x)^2 exp(-x^2 / 2 s^2) dx, in closed form
    wall = s * math.sqrt(math.pi / 2) * (r**2 + s**2) + 2 * r * s**2
    return 4 * math.pi * (r**3 / 3 + wall)


def step_log_weight(df_cav_kt: float, df_bulk_kt: float, volume_nm3: float,
                    rho_per_nm3: float, n: int) -> float:  # fmt: skip
    """``ln(w_N / w_(N-1))`` for the N-th water."""
    return math.log(rho_per_nm3 * volume_nm3 / n) + df_cav_kt - df_bulk_kt


def hydration(ln_steps: Sequence[float], sd: Sequence[float], n_draws: int = 20000,
              seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """Occupancy distribution and binding shift from the step log-weights of waters 1..N.

    ``sd`` are the independent errors of the steps (kT); they are propagated by Monte Carlo
    because the shift is bounded at zero and its error is not symmetric.
    """
    steps, err = np.asarray(ln_steps, float), np.asarray(sd, float)

    def lnw(s: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros((*s.shape[:-1], 1)), np.cumsum(s, axis=-1)], axis=-1)

    def shift(lw: np.ndarray) -> np.ndarray:
        return np.logaddexp.reduce(lw, axis=-1)

    best = lnw(steps)
    draws = lnw(np.random.default_rng(seed).normal(steps, err, (n_draws, len(steps))))
    sh = shift(draws)
    p_dry = np.exp(-sh)
    return {
        "ln_w": best.tolist(),
        "p_n": np.exp(best - shift(best)).tolist(),
        "p_dry": float(np.exp(-shift(best))),
        "p_dry_sd": float(p_dry.std(ddof=1)),
        "p_dry_ci95": np.percentile(p_dry, [2.5, 97.5]).tolist(),
        "shift_kT": float(shift(best)),
        "shift_kT_sd": float(sh.std(ddof=1)),
        "shift_kT_ci95": np.percentile(sh, [2.5, 97.5]).tolist(),
    }


def wet_fraction_sd(p: Sequence[float]) -> float:
    """Error of a mean wet fraction over independent replicates, never zero.

    The larger of the replicate standard error and the sd of a Jeffreys Beta posterior with
    one trial per replicate: replicates that never changed state are ``n`` observations,
    not proof that the fraction is exactly 0 or 1.
    """
    x = np.asarray(p, float)
    n, k = len(x), float(np.sum(x))
    a, b = k + 0.5, n - k + 0.5
    jeffreys = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    spread = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return max(jeffreys, spread)


def count_changes(n: Sequence[int]) -> tuple[int, int]:
    """(entries, exits): summed increases and decreases of the occupancy between frames."""
    d = np.diff(np.asarray(n, int))
    return int(d[d > 0].sum()), int(-d[d < 0].sum())


def waters_of(topology: Any) -> list[list[int]]:
    """Atom indices ``[O, H, H]`` of every water, in file order.

    Recognised by composition, because the prepared files name solvent residues ``UNK``.
    """
    out = []
    for r in topology.residues():
        el = [a.element.symbol if a.element is not None else "" for a in r.atoms()]
        if sorted(el) == ["H", "H", "O"]:
            idx = [a.index for a in r.atoms()]
            o = el.index("O")
            out.append([idx[o], *[i for k, i in enumerate(idx) if k != o]])
    return out


def delete_atoms(system: Any, atoms: Sequence[int]) -> Any:
    """A copy of ``system`` without ``atoms`` (whole molecules only)."""
    import openmm

    gone = {int(a) for a in atoms}
    keep = [i for i in range(system.getNumParticles()) if i not in gone]
    new = {old: k for k, old in enumerate(keep)}
    out = openmm.System()
    out.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    for i in keep:
        out.addParticle(system.getParticleMass(i))

    def mapped(ids: Sequence[int]) -> list[int] | None:
        inside = [i in new for i in ids]
        if any(inside) and not all(inside):
            raise ValueError(f"atoms {list(ids)} span kept and deleted atoms")
        return [new[i] for i in ids] if all(inside) else None

    for c in range(system.getNumConstraints()):
        i, j, d = system.getConstraintParameters(c)
        if (m := mapped([i, j])) is not None:
            out.addConstraint(*m, d)
    for f in system.getForces():
        if isinstance(f, openmm.NonbondedForce):
            g = openmm.NonbondedForce()
            g.setNonbondedMethod(f.getNonbondedMethod())
            g.setCutoffDistance(f.getCutoffDistance())
            g.setUseSwitchingFunction(f.getUseSwitchingFunction())
            g.setSwitchingDistance(f.getSwitchingDistance())
            g.setUseDispersionCorrection(f.getUseDispersionCorrection())
            g.setEwaldErrorTolerance(f.getEwaldErrorTolerance())
            g.setPMEParameters(*f.getPMEParameters())
            g.setExceptionsUsePeriodicBoundaryConditions(
                f.getExceptionsUsePeriodicBoundaryConditions()
            )
            if f.getNumParticleParameterOffsets() or f.getNumExceptionParameterOffsets():
                raise ValueError("NonbondedForce with parameter offsets is not supported")
            for i in keep:
                g.addParticle(*f.getParticleParameters(i))
            for k in range(f.getNumExceptions()):
                i, j, *p = f.getExceptionParameters(k)
                if (m := mapped([i, j])) is not None:
                    g.addException(*m, *p)
        elif isinstance(f, openmm.HarmonicBondForce):
            g = _copy_terms(f, openmm.HarmonicBondForce(), "Bond", 2, mapped)
        elif isinstance(f, openmm.HarmonicAngleForce):
            g = _copy_terms(f, openmm.HarmonicAngleForce(), "Angle", 3, mapped)
        elif isinstance(f, openmm.PeriodicTorsionForce):
            g = _copy_terms(f, openmm.PeriodicTorsionForce(), "Torsion", 4, mapped)
        elif isinstance(f, openmm.CMMotionRemover):
            g = openmm.CMMotionRemover(f.getFrequency())
        else:
            raise ValueError(f"cannot delete atoms from a {type(f).__name__}")
        g.setForceGroup(f.getForceGroup())
        g.setName(f.getName())
        out.addForce(g)
    return out


def _copy_terms(src: Any, dst: Any, term: str, n_atoms: int, mapped: Any) -> Any:
    dst.setUsesPeriodicBoundaryConditions(src.usesPeriodicBoundaryConditions())
    for k in range(getattr(src, f"getNum{term}s")()):
        p = getattr(src, f"get{term}Parameters")(k)
        if (m := mapped(p[:n_atoms])) is not None:
            getattr(dst, f"add{term}")(*m, *p[n_atoms:])
    return dst


def confine(system: Any, anchor: Sequence[int], oxygens: Sequence[int], radius_nm: float,
            spring_kj_mol_nm2: float) -> None:  # fmt: skip
    """Add a flat-bottom sphere around the centroid of ``anchor`` for each water oxygen."""
    import openmm

    f = openmm.CustomCentroidBondForce(
        2, "step(d - r0) * (kfb / 2) * (d - r0)^2; d = distance(g1, g2)"
    )
    f.addPerBondParameter("r0")
    f.addPerBondParameter("kfb")
    g0 = f.addGroup(list(anchor), [1.0] * len(anchor))
    for o in oxygens:
        f.addBond([g0, f.addGroup([int(o)], [1.0])], [float(radius_nm), float(spring_kj_mol_nm2)])
    f.setUsesPeriodicBoundaryConditions(True)
    f.setName("CavityWaterConfinement")
    system.addForce(f)


def cavity_sites(
    solute_nm: np.ndarray,
    centre_nm: np.ndarray,
    radius_nm: float,
    n: int,
    min_solute_nm: float = 0.20,
    min_water_nm: float = 0.25,
) -> np.ndarray:
    """``n`` starting oxygen positions in the voids of the sphere, roomiest first."""
    g = np.arange(-radius_nm, radius_nm + 1e-9, 0.025)
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    grid = centre_nm + grid[np.linalg.norm(grid, axis=1) <= 0.9 * radius_nm]
    near = solute_nm[np.linalg.norm(solute_nm - centre_nm, axis=1) < radius_nm + 0.5]
    room = np.min(np.linalg.norm(grid[:, None] - near[None], axis=2), axis=1)
    grid, room = grid[room >= min_solute_nm], room[room >= min_solute_nm]
    sites: list[np.ndarray] = []
    for _ in range(n):
        if not len(grid):
            raise ValueError(f"only {len(sites)} of {n} waters fit in the cavity")
        k = int(np.argmax(room))
        sites.append(grid[k])
        far = np.linalg.norm(grid - grid[k], axis=1) >= min_water_nm
        grid, room = grid[far], room[far]
    return np.array(sites).reshape(-1, 3)


def move_waters(xyz_nm: np.ndarray, waters: Sequence[Sequence[int]], centre_nm: np.ndarray,
                sites_nm: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:  # fmt: skip
    """Move the bulk waters farthest from the cavity onto ``sites``; (positions, moved)."""
    xyz = np.array(xyz_nm, float)
    ox = np.array([w[0] for w in waters])
    order = np.argsort(-np.linalg.norm(xyz[ox] - centre_nm, axis=1))[: len(sites_nm)]
    moved = [list(waters[i]) for i in order]
    for w, s in zip(moved, sites_nm, strict=True):
        xyz[w] += s - xyz[w[0]]
    return xyz, moved


__all__ = [
    "cavity_sites",
    "confine",
    "count_changes",
    "delete_atoms",
    "flat_bottom_volume_nm3",
    "hydration",
    "move_waters",
    "step_log_weight",
    "waters_of",
    "wet_fraction_sd",
]
