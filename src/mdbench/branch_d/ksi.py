"""Branch D, ketosteroid isomerase: the active-site electric field on the 19-NT C=O bond.

The scored observable is the ensemble-average field projected onto that bond, which
vibrational Stark effect spectroscopy measures directly
(``data/experimental/ksi_field_vs_barrier.yml``). Magnitudes are compared, not signed
values: see :mod:`mdbench.engines.efield` for why.

- L0 ``null_bulk_water_field``: the field bulk water exerts on a C=O, for every variant.
  The null hypothesis is that the active site is no better organised than water. Costs no
  simulation and uses a published number, so it fits nothing.
- L1 ``static_crystal_field``: the force field's fixed point charges on the crystal
  geometry, one structure, no sampling. Uncertainty from the cutoff spread.
- L2 ``md_mean_field``: the same sum averaged over short explicit-solvent MD, several
  replicates. Uncertainty from the replicate spread and the within-run block error.

The source reports that neither a static structure nor classical MD reproduces its fields,
so these levels are expected to fail; reproducing that failure is the point.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mdbench.branch_a.cb7_prep import FILES, read_system
from mdbench.branch_c.adk import read_pdb, repo_path
from mdbench.engines import efield
from mdbench.registry import register

FIELD_UNITS = "MV/cm"


def _gt(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return yaml.safe_load(repo_path(cfg["ksi"]["ground_truth"]).read_text())


def _prep_record(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return yaml.safe_load(repo_path(cfg["ksi"]["prep_record"]).read_text())


def selected_variants(cfg: Mapping[str, Any], gt: Mapping[str, Any]) -> list[str]:
    """Variant ids this run covers (config order, or every verified one)."""
    want = cfg["ksi"].get("variants")
    if want and want != "all":
        return [str(v) for v in want]
    return [k for k, v in gt["variants"].items() if v.get("verified_on")]


def reference_for(gt: Mapping[str, Any], vid: str) -> tuple[float | None, str | None]:
    """(field magnitude, reference_source) for a variant, or (None, None) if unverified."""
    var = gt["variants"].get(vid, {})
    value = var.get("field_magnitude_MV_cm")
    if value is None or not var.get("verified_on"):
        return None, None
    return float(value), f"doi:{gt['doi']} ({gt['location'].split(chr(10))[0].strip()})"


def row(
    gt: Mapping[str, Any],
    vid: str,
    prediction: float,
    uncertainty: float,
    observable: str = "field_magnitude_on_19NT_CO",
) -> dict[str, Any]:
    """One result row for a variant, with the reference attached when it is verified."""
    ref, src = reference_for(gt, vid)
    out: dict[str, Any] = {
        "system": f"ksi_{vid}",
        "prediction": float(prediction),
        "uncertainty": float(uncertainty),
        "reference": ref,
        "reference_source": src,
    }
    from mdbench.schema import COLUMNS

    if "observable" in COLUMNS:  # schema with explicit observable/units columns
        out["observable"] = observable
        out["units"] = FIELD_UNITS
    return out


def _json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: np.asarray(o).tolist()))


# --------------------------------------------------------------------------- L0 null


@register(branch="d", system="ksi", level="L0", method="null_bulk_water_field")
def ksi_l0_null(cfg: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    """The null: every variant feels the field bulk water exerts on a C=O.

    The value (~40 MV/cm) and its provenance are in the reference file's ``derived``
    block. It is quoted with a "~" in the source, so ``null_model.relative_uncertainty``
    sets a deliberately wide error bar rather than pretending to a digit that was never
    published. Nothing is fitted: the same number is predicted for every variant, so the
    null scores exactly as well as the claim "the active site is just water".
    """
    gt = _gt(cfg)
    value = float(gt["derived"]["water_field_on_CO_MV_cm"])
    rel = float(cfg["null_model"]["relative_uncertainty"])
    rows = [row(gt, vid, value, value * rel) for vid in selected_variants(cfg, gt)]
    _json(
        {
            "null_value_MV_cm": value,
            "relative_uncertainty": rel,
            "source": gt["derived"]["water_field_note"],
            "rows": rows,
        },
        run_dir / "l0_null.json",
    )
    return rows


# --------------------------------------------------------------------- field machinery


def system_charges(system_xml: Path) -> np.ndarray:
    """Per-particle charges (e) of a serialised OpenMM system."""
    from openmm import NonbondedForce, unit

    system = read_system(system_xml)
    nb = next(
        f for f in system.getForces() if isinstance(f, NonbondedForce)
    )  # build_guest combines the nonbonded forces
    return np.array(
        [
            nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
            for i in range(system.getNumParticles())
        ]
    )


def probe_indices(
    prep: Mapping[str, Any], prepared_dir: Path, vid: str
) -> tuple[list[int], int, int]:
    """(ligand atom indices in the complex, probe C index, probe O index).

    Ligand indices come from ``indices.json``, the file the builder writes and branch A
    also reads; the probe bond indices were recorded at preparation time. Both are checked
    here, because an off-by-one would compute the field on the wrong bond and still look
    like a plausible number.
    """
    guest = [int(i) for i in json.loads((prepared_dir / vid / "indices.json").read_text())["guest"]]
    bond = prep["variants"][vid]["probe_bond_complex_indices"]
    c_idx, o_idx = int(bond["carbon"]), int(bond["oxygen"])
    missing = [i for i in (c_idx, o_idx) if i not in set(guest)]
    if missing:
        raise ValueError(
            f"{vid}: probe atoms {missing} are not ligand atoms {guest[0]}..{guest[-1]}"
        )
    return guest, c_idx, o_idx


def field_on_frame(
    positions_A: np.ndarray,
    charges: np.ndarray,
    guest: Sequence[int],
    c_idx: int,
    o_idx: int,
    cutoffs_A: Sequence[float],
    box_A: np.ndarray | None,
) -> dict[str, Any]:
    """Projection at the nominal (first) cutoff plus the whole cutoff series."""
    series = efield.field_vs_cutoff(
        positions_A, charges, guest, c_idx, o_idx, cutoffs_A, box_A=box_A
    )
    nominal = efield.bond_field(
        positions_A, charges, guest, c_idx, o_idx, cutoff_A=float(cutoffs_A[0]), box_A=box_A
    )
    return {**nominal, "cutoff_series": series}


def _cutoff_spread(series: Mapping[str, Sequence[float]]) -> float:
    """Half the range of the projection across cutoffs: the truncation uncertainty."""
    v = np.asarray(series["projection_MV_cm"], float)
    return float(0.5 * (v.max() - v.min())) if v.size > 1 else 0.0


# ----------------------------------------------------------------------- L1 static


@register(branch="d", system="ksi", level="L1", method="static_crystal_field")
def ksi_l1_static(cfg: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    """Field from fixed point charges on the prepared crystal geometry; no sampling.

    The solvated complex PDB written by the preparation is used, so bulk water and ions
    are included at their packmol-placed positions. This is one configuration: the number
    has no thermal average in it, and the uncertainty reported covers only the cutoff
    truncation, not that far larger error. The water placement is not equilibrated, which
    is itself part of what makes this level crude.
    """
    gt = _gt(cfg)
    prep = _prep_record(cfg)
    prepared = repo_path(cfg["ksi"]["prepared_dir"])
    cutoffs = list(cfg["field"]["cutoffs_A"])
    rows, diag = [], {}
    for vid in selected_variants(cfg, gt):
        t0 = time.perf_counter()
        d = prepared / vid
        pdb = read_pdb(d / FILES["complex_pdb"])
        from openmm import unit

        pos = np.asarray(pdb.positions.value_in_unit(unit.angstrom))
        charges = system_charges(d / FILES["complex_system"])
        if len(charges) != len(pos):
            raise ValueError(f"{vid}: {len(charges)} charges for {len(pos)} atoms")
        box_A = (
            efield.orthorhombic_box_A(pdb.topology.getPeriodicBoxVectors())
            if cfg["field"]["minimum_image"]
            else None
        )
        guest, c_idx, o_idx = probe_indices(prep, prepared, vid)
        res = field_on_frame(pos, charges, guest, c_idx, o_idx, cutoffs, box_A)
        unc = _cutoff_spread(res["cutoff_series"])
        edge = efield.distance_to_boundary_A(pos, 0.5 * (pos[c_idx] + pos[o_idx]))
        if box_A is None and max(cutoffs) > edge:
            raise ValueError(
                f"{vid}: cutoffs reach {max(cutoffs)} A but the probe is only {edge:.1f} A "
                "from the edge of the coordinates. Shorten field.cutoffs_A."
            )
        rows.append(row(gt, vid, abs(res["projection_MV_cm"]), unc))
        diag[vid] = {**res, "wall_clock_s": round(time.perf_counter() - t0, 2),
                     "probe_to_boundary_A": round(edge, 1),
                     "box_A": None if box_A is None else box_A.tolist()}  # fmt: skip
    _json({"cutoffs_A": cutoffs, "variants": diag, "rows": rows}, run_dir / "l1_static_field.json")
    return rows


# ---------------------------------------------------------------------------- L2 MD


def frame_fields(
    run: Path,
    charges: np.ndarray,
    guest: Sequence[int],
    c_idx: int,
    o_idx: int,
    cutoffs_A: Sequence[float],
    minimum_image: bool,
) -> dict[str, Any]:
    """Projected field on every stored frame of one MD run.

    The trajectory must hold **every** atom (``md.xtc_selection: all``): water and ions
    carry much of the field, and a solute-only trajectory would silently leave them out.
    """
    import MDAnalysis as mda

    u = mda.Universe(str(run / "topology.pdb"), str(run / "traj.xtc"))
    if u.atoms.n_atoms != len(charges):
        raise ValueError(
            f"{run}: trajectory has {u.atoms.n_atoms} atoms but the system has "
            f"{len(charges)} charges. Set md.xtc_selection: all for this run."
        )
    vals, series = [], []
    for ts in u.trajectory:
        box_A = None
        if minimum_image and ts.dimensions is not None:
            a, b, c, al, be, ga = (float(x) for x in ts.dimensions)
            if not all(abs(x - 90.0) < 1e-3 for x in (al, be, ga)):
                raise ValueError(
                    f"{run}: minimum_image needs an orthorhombic box, got angles "
                    f"{al:.1f}/{be:.1f}/{ga:.1f}. Set field.minimum_image: false."
                )
            box_A = np.array([a, b, c])
        res = field_on_frame(
            np.asarray(ts.positions, float), charges, guest, c_idx, o_idx, cutoffs_A, box_A
        )
        vals.append(res["projection_MV_cm"])
        series.append(res["cutoff_series"]["projection_MV_cm"])
    if not vals:
        raise ValueError(f"{run}: trajectory has no frames")
    return {"values": vals, "cutoff_series": np.asarray(series, float).mean(axis=0).tolist()}


@register(branch="d", system="ksi", level="L2", method="md_mean_field", pausable=True)
def ksi_l2_md(cfg: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    """Field averaged over short explicit-solvent MD, several replicates.

    Per replicate the field is evaluated on every stored frame. The estimate is the mean
    over pooled frames; the uncertainty combines, in quadrature, the standard error over
    replicate means, a block standard error within the pooled series, and the cutoff
    spread of the frame-averaged field. Needs a GPU; trajectories land under ``runs/d/ksi``.
    """
    from mdbench.engines.md import run_md

    gt = _gt(cfg)
    prep = _prep_record(cfg)
    prepared = repo_path(cfg["ksi"]["prepared_dir"])
    cutoffs = list(cfg["field"]["cutoffs_A"])
    minimum_image = bool(cfg["field"]["minimum_image"])
    n_rep = int(cfg["analysis"]["n_replicates"])
    n_blocks = int(cfg["analysis"]["n_blocks"])
    if str(cfg["md"].get("xtc_selection")) != "all":
        raise ValueError("branch D L2 needs md.xtc_selection: all (water carries the field)")
    rows, diag = [], {}
    for vid in selected_variants(cfg, gt):
        d = prepared / vid
        charges = system_charges(d / FILES["complex_system"])
        guest, c_idx, o_idx = probe_indices(prep, prepared, vid)
        pdb = read_pdb(d / FILES["complex_pdb"])
        system = read_system(d / FILES["complex_system"])
        box = pdb.topology.getPeriodicBoxVectors()
        per_rep: list[dict[str, Any]] = []
        for rep in range(n_rep):
            rep_dir = run_dir / vid / f"rep_{rep}"
            md_cfg = dict(cfg["md"])
            base_seed = int(md_cfg.get("seed") or 0)
            md_cfg["seed"] = base_seed + rep if base_seed else 0
            res = run_md(
                pdb.topology,
                system,
                pdb.positions,
                md_cfg,
                rep_dir,
                box_vectors=box,
            )
            fields = frame_fields(rep_dir, charges, guest, c_idx, o_idx, cutoffs, minimum_image)
            vals = fields["values"]
            per_rep.append({
                "replicate": rep,
                "n_frames": len(vals),
                "mean_MV_cm": float(np.mean(vals)),
                "sd_MV_cm": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "cutoff_series_MV_cm": fields["cutoff_series"],
                "wall_clock_s": res.wall_clock_s,
                "ns_per_day": res.ns_per_day,
                "gpu": res.gpu,
                "values_MV_cm": vals,
            })  # fmt: skip
        pooled = np.concatenate([np.asarray(r["values_MV_cm"], float) for r in per_rep])
        means = np.array([r["mean_MV_cm"] for r in per_rep])
        nb = max(2, min(n_blocks, pooled.size))
        block_means = [b.mean() for b in np.array_split(pooled, nb) if b.size]
        block_sem = float(np.std(block_means, ddof=1) / math.sqrt(len(block_means)))
        rep_sem = float(np.std(means, ddof=1) / math.sqrt(means.size)) if means.size > 1 else 0.0
        cut = _cutoff_spread({
            "projection_MV_cm": np.mean([r["cutoff_series_MV_cm"] for r in per_rep], axis=0)
        })  # fmt: skip
        unc = math.sqrt(block_sem**2 + rep_sem**2 + cut**2)
        r = row(gt, vid, abs(float(pooled.mean())), unc)
        r["wall_clock_s"] = float(sum(x["wall_clock_s"] for x in per_rep))
        r["gpu"] = per_rep[0]["gpu"]
        rows.append(r)
        diag[vid] = {
            "per_replicate": [{k: v for k, v in x.items() if k != "values_MV_cm"} for x in per_rep],
            "pooled_mean_MV_cm": float(pooled.mean()),
            "pooled_sd_MV_cm": float(pooled.std(ddof=1)) if pooled.size > 1 else 0.0,
            "block_sem_MV_cm": block_sem,
            "replicate_sem_MV_cm": rep_sem,
            "cutoff_spread_MV_cm": cut,
            "n_frames_total": int(pooled.size),
            "total_charge_e": float(np.sum(charges)),
        }
        np.save(run_dir / f"{vid}_frame_fields.npy", pooled)
    _json({"cutoffs_A": cutoffs, "variants": diag, "rows": rows}, run_dir / "l2_md_field.json")
    return rows


__all__ = ["ksi_l0_null", "ksi_l1_static", "ksi_l2_md", "selected_variants", "system_charges"]
