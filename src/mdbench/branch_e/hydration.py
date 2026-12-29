"""Hydration free energy for branch E: moving a neutral small molecule into water.

Why this branch exists: branches A, C and D each ended up limited by the force field rather
than by sampling. Hydration free energy isolates that error. The solute is small enough that
sampling is not seriously in question, the reference set is large and well measured, and the
answer depends on exactly the same nonbonded parameters that set binding affinities. A branch
that scores it tells the other three how much of their error was the force field all along.

Runners (``method``):

- L0 ``null_heavy_atom_count``: leave-one-out linear fit of the hydration free energy on
  heavy-atom count, the same null branch A uses, so the two branches' nulls are comparable.
- L1 ``gbsa_obc2_single_conformer``: one generated conformer, minimised in vacuum, scored
  with the OBC2 generalized-Born model plus its surface term - the implicit-solvent estimate
  that costs seconds and uses no simulation. Shares :func:`mdbench.engines.mmgbsa.add_gb`
  with branch A's L2, so the solvent model is literally the same code.

Not implemented yet, and deliberately not faked (both need the GPU):

- L2 ``gbsa_obc2_md``: the same OBC2 term averaged over short explicit-solvent MD.
- L3 ``alchemical_decoupling_mbar``: the rigorous answer - decouple the solute from water by
  alchemical stages and solve with MBAR, the method the reference values are meant to test.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mdbench.branch_a.common import loo_linear
from mdbench.branch_c.adk import repo_path, sha256_file
from mdbench.registry import register

#: Columns of FreeSolv's semicolon-delimited database.txt, in order.
FIELDS = (
    "id", "smiles", "iupac", "expt", "expt_unc", "calc", "calc_unc",
    "expt_ref", "calc_ref", "notes",
)  # fmt: skip


def load_database(path: str | Path) -> list[dict[str, Any]]:
    """Every FreeSolv row as a dict, with the numeric columns parsed."""
    rows = []
    for line in repo_path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < len(FIELDS):
            parts += [""] * (len(FIELDS) - len(parts))
        rec = dict(zip(FIELDS, parts[: len(FIELDS)], strict=True))
        for key in ("expt", "expt_unc", "calc", "calc_unc"):
            try:
                rec[key] = float(rec[key])
            except ValueError:
                rec[key] = None
        rows.append(rec)
    if not rows:
        raise ValueError(f"{path}: no data rows parsed")
    return rows


def heavy_atoms(smiles: str) -> int:
    """Heavy-atom count from SMILES, by RDKit."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES does not parse: {smiles}")
    return mol.GetNumHeavyAtoms()


def select_compounds(db: Sequence[Mapping[str, Any]], sel: Mapping[str, Any]) -> list[dict]:
    """The scored subset, by the rule recorded in the ground-truth file.

    Neutral, size-bounded, well-measured, then sampled at evenly spaced ranks of the
    experimental value so the set spans the range. Deterministic, and blind to any computed
    result: nothing here can be tuned by how a method scored.
    """
    from rdkit import Chem

    lo, hi = int(sel.get("min_heavy", 4)), int(sel.get("max_heavy", 16))
    max_unc = float(sel.get("max_uncertainty", 0.3))
    want = int(sel.get("n_compounds", 16))
    pool = []
    for rec in db:
        mol = Chem.MolFromSmiles(rec["smiles"])
        if mol is None or rec["expt"] is None or rec["expt_unc"] is None:
            continue
        if Chem.GetFormalCharge(mol) != 0 or rec["expt_unc"] > max_unc:
            continue
        n = mol.GetNumHeavyAtoms()
        if lo <= n <= hi:
            pool.append({**rec, "n_heavy": n})
    if len(pool) < want:
        raise ValueError(f"only {len(pool)} compounds pass the filter, {want} requested")
    pool.sort(key=lambda r: (r["expt"], r["id"]))  # id breaks ties, so the order is total
    ranks = np.linspace(0, len(pool) - 1, want).round().astype(int)
    if len(set(ranks.tolist())) != want:  # pragma: no cover - only if want > len(pool)
        raise ValueError("stratified ranks collided; lower n_compounds")
    return [pool[int(i)] for i in ranks]


def compounds(cfg: Mapping[str, Any]) -> tuple[list[dict], dict[str, Any]]:
    """The selected compounds and a provenance record of where they came from."""
    gt = yaml.safe_load(repo_path(cfg["hydration"]["ground_truth"]).read_text())
    data_file = cfg["hydration"].get("data_file") or gt["data_file"]
    db = load_database(data_file)
    sel = {
        **(gt.get("selection", {}).get("defaults") or {}),
        **(cfg["hydration"].get("selection") or {}),
    }
    picked = select_compounds(db, sel)
    record = {
        "database": str(data_file),
        "database_sha256": sha256_file(repo_path(data_file)),
        "n_in_database": len(db),
        "selection": sel,
        "doi": gt.get("doi"),
        "citation": gt.get("citation"),
        "licence": gt.get("licence"),
    }
    return picked, record


def _row(rec: Mapping[str, Any], prediction: float, uncertainty: float) -> dict[str, Any]:
    """One result row for one compound, with its own measured value attached."""
    return {
        "system": f"freesolv_{rec['id'].replace('mobley_', '')}",
        "observable": "hydration_free_energy",
        "units": "kcal/mol",
        "prediction": float(prediction),
        "uncertainty": float(uncertainty),
        "reference": float(rec["expt"]),
        "reference_source": f"FreeSolv v0.52 ({rec['id']}); primary doi:{rec['expt_ref']}",
    }


def _json(obj: Any, path: Path) -> None:
    import json

    path.write_text(
        json.dumps(obj, indent=1, default=lambda o: getattr(o, "tolist", lambda: str(o))())
    )


# --------------------------------------------------------------------------- L0


@register(branch="e", system="hydration", level="L0", method="null_heavy_atom_count")
def e_l0_null(cfg: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    """Hydration free energy from heavy-atom count alone, leave-one-out over the set.

    Branch A's null in the same form, on purpose: if size alone predicts hydration as well as
    it predicts binding, that says something about both test sets.
    """
    t0 = time.perf_counter()
    picked, record = compounds(cfg)
    n_heavy = np.array([r["n_heavy"] for r in picked], float)
    expt = np.array([r["expt"] for r in picked], float)
    pred, sd = loo_linear(n_heavy, expt)
    wall = (time.perf_counter() - t0) / len(picked)
    _json(
        {
            **record,
            "compounds": [r["id"] for r in picked],
            "n_heavy": n_heavy.tolist(),
            "experimental": expt.tolist(),
            "prediction": pred.tolist(),
            "sd": sd.tolist(),
            "full_fit_slope_intercept": np.polyfit(n_heavy, expt, 1).tolist(),
        },
        run_dir / "l0_null.json",
    )
    return [
        {**_row(r, p, s), "wall_clock_s": wall} for r, p, s in zip(picked, pred, sd, strict=True)
    ]


# --------------------------------------------------------------------------- L1


def implicit_solvation_kcal(smiles: str, forcefield: str, minimise_steps: int = 500) -> dict:
    """OBC2 solvation free energy of one generated conformer, in kcal/mol.

    The solute is parameterised exactly as every ligand in this project is, then minimised in
    vacuum; the solvation term is the OBC2 generalized-Born energy plus its surface term at
    that geometry. One conformer and no sampling is what makes this L1 rather than L2: a
    flexible solute whose shape changes on solvation is outside what this level can see.
    """
    import openmm
    from openff.toolkit import ForceField, Molecule
    from openmm import unit

    from mdbench.branch_a.cb7_prep import gb_atom_table
    from mdbench.engines.mmgbsa import add_gb

    mol = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
    mol.generate_conformers(n_conformers=1)
    ff = ForceField(forcefield)
    system = ff.create_interchange(mol.to_topology()).to_openmm_system(
        combine_nonbonded_forces=True
    )
    positions = np.asarray(mol.conformers[0].m_as("nanometer"), float) * unit.nanometer

    def energy(sys_: Any, pos: Any, minimise: int = 0) -> tuple[float, Any]:
        ctx = openmm.Context(
            sys_, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("CPU")
        )
        ctx.setPositions(pos)
        if minimise:
            openmm.LocalEnergyMinimizer.minimize(ctx, 0.5, int(minimise))
        state = ctx.getState(getEnergy=True, getPositions=True)
        return (
            state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole),
            state.getPositions(),
        )

    _, relaxed = energy(system, positions, minimise_steps)
    e_vac, _ = energy(system, relaxed)
    elements, neighbour = gb_atom_table([mol])
    e_solv, _ = energy(add_gb(system, elements, neighbour), relaxed)
    return {
        "dG_hydration_kcal_mol": e_solv - e_vac,
        "e_vacuum_kcal_mol": e_vac,
        "e_implicit_kcal_mol": e_solv,
        "n_atoms": int(mol.n_atoms),
    }


@register(branch="e", system="hydration", level="L1", method="gbsa_obc2_single_conformer")
def e_l1_gbsa(cfg: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    """Implicit-solvent hydration free energy on one minimised conformer per compound."""
    picked, record = compounds(cfg)
    ffname = cfg["hydration"]["forcefield"]
    steps = int(cfg["hydration"].get("minimise_steps", 500))
    # One conformer is a choice, not a measurement, so the uncertainty cannot come from the
    # calculation. It is set from the model's own documented accuracy for this observable.
    unc = float(cfg["hydration"]["model_uncertainty_kcal_mol"])
    rows, diag = [], {}
    for rec in picked:
        t0 = time.perf_counter()
        out = implicit_solvation_kcal(rec["smiles"], ffname, steps)
        wall = time.perf_counter() - t0
        diag[rec["id"]] = {**out, "smiles": rec["smiles"], "wall_clock_s": round(wall, 2)}
        rows.append({**_row(rec, out["dG_hydration_kcal_mol"], unc), "wall_clock_s": wall})
    _json({**record, "forcefield": ffname, "compounds": diag}, run_dir / "l1_gbsa.json")
    return rows


__all__ = [
    "compounds",
    "heavy_atoms",
    "implicit_solvation_kcal",
    "load_database",
    "select_compounds",
]
