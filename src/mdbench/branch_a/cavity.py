"""Branch A, question 3: does water in the empty T4L L99A cavity move the binding result?

The preparation removes every water from the cavity, so each level assumes a dry empty
pocket. These runners test that assumption on the benzene system (181L); the relation to a
binding free energy is derived in :mod:`mdbench.engines.cavity_water`.

- L2 ``cavity_occupancy_md``: unbiased MD started dry and started wet, waters in the
  cavity sphere counted per frame. ``cavity.keep_ligand`` chooses the empty pocket or the
  bound complex. Row: fraction of time with at least one water, per starting count.
- L3 ``cavity_water_abfe`` (``mdbench-fe``): free energy of adding the N-th water, by
  decoupling it in the cavity and in bulk water.
- L3 ``cavity_water_shift``: combines waters 1..N into ``p_dry`` and the binding shift.

``system`` carries the observable (``t4l_apo.p_wet.start0``), and ``reference`` is null:
no measured value has been read from a source yet, so branch A's scorer ignores the rows.
"""

from __future__ import annotations

import copy
import gzip
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mdbench import budget, progress
from mdbench.branch_a.common import KCAL_PER_KJ
from mdbench.branch_a.ladder import _block_sem, _json, min_image, prepared
from mdbench.branch_c.adk import repo_path
from mdbench.engines import cavity_water as cw
from mdbench.registry import register
from mdbench.schema import COLUMNS


def _row(name: str, observable: str, units: str, pred: float, unc: float, wall: float,
         gpu: str) -> dict[str, Any]:  # fmt: skip
    row = {
        "system": name, "observable": observable, "units": units, "prediction": float(pred),
        "uncertainty": float(unc), "reference": None, "reference_source": None,
        "wall_clock_s": float(wall), "gpu": gpu,
    }  # fmt: skip
    # `observable` and `units` are being added to the schema; emit them once it has them.
    return {k: v for k, v in row.items() if k in COLUMNS}


def load_pocket(cfg: Mapping[str, Any], keep_ligand: bool) -> dict[str, Any]:
    """The prepared complex, with or without its ligand: system, topology, positions, groups."""
    from openmm import app, unit

    from mdbench.branch_a.cb7_prep import read_system
    from mdbench.branch_c.adk import read_pdb

    gid = cfg["cavity"]["source_ligand"]
    idx = json.loads(prepared(cfg, gid, "indices").read_text())
    pdb = read_pdb(prepared(cfg, gid, "complex_pdb"))
    system = read_system(prepared(cfg, gid, "complex_system"))
    host, guest = idx["complex"]["host"], idx["complex"]["guest"]
    top, pos = pdb.topology, pdb.getPositions(asNumpy=True)
    solute = host + guest
    if not keep_ligand:
        if max(host) > min(guest):
            raise ValueError(f"{gid}: ligand atoms must follow the protein")
        system = cw.delete_atoms(system, guest)
        mod = app.Modeller(top, pdb.positions)
        gone = set(guest)
        mod.delete([a for a in top.atoms() if a.index in gone])
        top, pos, solute = mod.topology, mod.positions, list(host)
    return {
        "system": system, "topology": top, "box": pdb.topology.getPeriodicBoxVectors(),
        "xyz": np.array([[c for c in p] for p in pos.value_in_unit(unit.nanometer)], float),
        "solute": solute, "anchor": idx["complex"]["restraint_host"], "waters": cw.waters_of(top),
    }  # fmt: skip


def place(p: Mapping[str, Any], n: int, radius_nm: float) -> tuple[np.ndarray, list[list[int]]]:
    """Positions with ``n`` bulk waters moved into the cavity, and which waters they are."""
    centre = p["xyz"][p["anchor"]].mean(0)
    sites = cw.cavity_sites(p["xyz"][p["solute"]], centre, radius_nm, n)
    return cw.move_waters(p["xyz"], p["waters"], centre, sites)


def count_in_sphere(oxygen_nm: np.ndarray, centre_nm: np.ndarray, box: np.ndarray,
                    radius_nm: float) -> int:  # fmt: skip
    """Waters whose oxygen lies within ``radius_nm`` of ``centre_nm``, minimum image."""
    d = min_image(oxygen_nm - centre_nm, box)
    return int(np.sum(np.linalg.norm(d, axis=1) < radius_nm))


# --------------------------------------------------------------------------- L2: MD


def occupancy_trace(rep: Path, anchor: list[int], oxygens: list[int],
                    radius_nm: float) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(time_ps, waters in the sphere) for one replicate; indices are trajectory indices."""
    import MDAnalysis as mda
    from MDAnalysis.lib.mdamath import triclinic_vectors

    u = mda.Universe(str(rep / "topology.pdb"), str(rep / "traj.xtc"))
    t, n = [], []
    for ts in u.trajectory:
        x = ts.positions.astype(float) / 10.0
        box = triclinic_vectors(ts.dimensions).astype(float) / 10.0
        t.append(ts.time)
        n.append(count_in_sphere(x[oxygens], x[anchor].mean(0), box, radius_nm))
    return np.asarray(t), np.asarray(n, int)


@register(branch="a", system="t4l", level="L2", method="cavity_occupancy_md", pausable=True)
def l2_occupancy(cfg: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    """Wet fraction of the cavity from unbiased MD, one row per starting water count."""
    from mdbench.engines.md import run_md

    c = cfg["cavity"]
    radius = float(c["radius_nm"])
    p = load_pocket(cfg, bool(c["keep_ligand"]))
    keep = sorted(p["solute"] + [w[0] for w in p["waters"]])
    new = {old: k for k, old in enumerate(keep)}
    anchor, oxygens = [new[i] for i in p["anchor"]], [new[w[0]] for w in p["waters"]]
    label = f"{c['source_ligand']}_complex" if c["keep_ligand"] else "t4l_apo"
    starts, seeds = [int(n) for n in c["starts"]], [int(s) for s in c["seeds"]]
    rows, detail = [], {}
    for i, n0 in enumerate(starts):
        xyz, _ = place(p, n0, radius)
        reps = []
        for k, seed in enumerate(seeds):
            rd = run_dir / f"start_{n0}" / f"rep_{k}"
            progress.stage(f"start {n0} waters, rep {k}", i * len(seeds) + k,
                           len(starts) * len(seeds))  # fmt: skip
            done = rd / "replicate.json"
            if done.exists():
                reps.append(json.loads(done.read_text()))
                continue
            if budget.stop_requested():
                raise budget.RunPaused(f"{rd}: not started, time budget used")
            md = copy.deepcopy(dict(cfg["md"])) | {"seed": seed + 100 * n0, "xtc_selection": keep}
            res = run_md(p["topology"], p["system"], xyz, md, rd, box_vectors=p["box"])
            t, n = occupancy_trace(rd, anchor, oxygens, radius)
            np.savez_compressed(rd / "occupancy.npz", time_ps=t, n_waters=n)
            used = n[t >= float(c["discard_ps"])]
            ins, outs = cw.count_changes(n)
            r = {
                "seed": md["seed"], "wet_fraction": float(np.mean(used > 0)),
                "mean_waters": float(used.mean()),
                "first_frame": int(n[0]), "last_frame": int(n[-1]),
                "entries": ins, "exits": outs, "n_frames": len(used),
                "block_sem": _block_sem((used > 0).astype(float), int(c["n_blocks"])),
                "wall_clock_s": res.wall_clock_s, "ns_per_day": res.ns_per_day, "gpu": res.gpu,
            }  # fmt: skip
            _json(r, done)
            reps.append(r)
        wet = [r["wet_fraction"] for r in reps]
        detail[str(n0)] = {"replicates": reps}
        rows.append(_row(f"{label}.p_wet.start{n0}", "cavity_wet_fraction", "fraction",
                         np.mean(wet), cw.wet_fraction_sd(wet),
                         sum(r["wall_clock_s"] for r in reps), reps[0]["gpu"]))  # fmt: skip
    _json({"label": label, "radius_nm": radius, "starts": detail}, run_dir / "l2_occupancy.json")
    return rows


# --------------------------------------------------------------------------- L3: free energy


def build_legs(cfg: Mapping[str, Any], out: Path) -> dict[str, dict[str, Any]]:
    """Write the cavity and bulk-water inputs in the form :func:`abfe.run_leg` reads."""
    import openmm
    from openmm import app

    from mdbench.branch_a.cb7_prep import read_system
    from mdbench.branch_c.adk import read_pdb

    c = cfg["cavity"]
    n = int(c["n_waters"])
    p = load_pocket(cfg, keep_ligand=False)
    xyz, moved = place(p, n, float(c["radius_nm"]))
    cw.confine(p["system"], p["anchor"], [w[0] for w in moved], float(c["radius_nm"]),
               float(c["wall_kj_mol_nm2"]))  # fmt: skip

    gid = c["source_ligand"]
    idx = json.loads(prepared(cfg, gid, "indices").read_text())["solvent"]
    pdb = read_pdb(prepared(cfg, gid, "solvent_pdb"))
    bulk = cw.delete_atoms(read_system(prepared(cfg, gid, "solvent_system")), idx["guest"])
    mod = app.Modeller(pdb.topology, pdb.positions)
    gone = set(idx["guest"])
    mod.delete([a for a in pdb.topology.atoms() if a.index in gone])
    bulk_waters = cw.waters_of(mod.topology)

    legs = {
        "cavity": (p["system"], p["topology"], xyz, moved[-1], p["box"]),
        "solvent": (bulk, mod.topology, None, bulk_waters[0], pdb.topology.getPeriodicBoxVectors()),
    }
    info: dict[str, dict[str, Any]] = {}
    for leg, (system, top, pos, water, box) in legs.items():
        d = out / leg
        d.mkdir(parents=True, exist_ok=True)
        top.setPeriodicBoxVectors(box)
        with gzip.open(d / "system.xml.gz", "wt") as fh:
            fh.write(openmm.XmlSerializer.serialize(system))
        with gzip.open(d / "start.pdb.gz", "wt") as fh:
            coords = mod.positions if pos is None else pos * openmm.unit.nanometer
            app.PDBFile.writeFile(top, coords, fh)
        info[leg] = {"guest": [int(i) for i in water]}
    info["cavity"].update(anchor=p["anchor"], oxygens=[w[0] for w in p["waters"]],
                          placed=[w[0] for w in moved])  # fmt: skip
    info["solvent"]["n_waters"] = len(bulk_waters)
    return info


def checkpoint_frames(nc: Path) -> Any:
    """Yield (state index, positions nm, box nm) from every checkpoint of an HREX file."""
    from openmm import unit
    from openmmtools import multistate

    rep = multistate.MultiStateReporter(str(nc), open_mode="r")
    try:
        last = rep.read_last_iteration(last_checkpoint=True)
        for it in range(rep.checkpoint_interval, last + 1, rep.checkpoint_interval):
            samples = rep.read_sampler_states(it)
            states = rep.read_replica_thermodynamic_states(it)
            for s, k in zip(samples or [], states, strict=False):
                yield (
                    int(k),
                    np.array(s.positions.value_in_unit(unit.nanometer), float),
                    np.array(s.box_vectors.value_in_unit(unit.nanometer), float),
                )
    finally:
        rep.close()


@register(branch="a", system="t4l", level="L3", method="cavity_water_abfe", pausable=True)
def l3_water(cfg: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    """Free energy of moving the N-th water from bulk into the cavity, ``-kT ln(w_N/w_N-1)``."""
    from mdbench.engines import abfe

    c, md = cfg["cavity"], cfg["md"]
    n, radius = int(c["n_waters"]), float(c["radius_nm"])
    index_file = run_dir / "inputs.json"
    if not index_file.exists():
        _json(build_legs(cfg, run_dir), index_file)
    info = json.loads(index_file.read_text())
    legs = {}
    for li, leg in enumerate(("solvent", "cavity")):
        d = run_dir / leg
        progress.stage(f"water {n}, {leg} leg", li, 2)
        done = d / "leg_result.json"
        if done.exists():
            legs[leg] = json.loads(done.read_text())
            continue
        if budget.stop_requested():
            raise budget.RunPaused(f"{leg}: not started, time budget used")
        # The NetCDF is kept until its checkpoint coordinates have been counted below.
        res = abfe.run_leg(
            leg=leg,
            system_xml=d / "system.xml.gz",
            pdb=d / "start.pdb.gz",
            indices={"guest": info[leg]["guest"]},
            guest_charge=0,
            cfg=cfg["abfe"] | {"delete_nc_after_analysis": False},
            md=md,
            out=d,
        )
        frames = checkpoint_frames(d / f"{leg}.nc")
        if leg == "solvent":
            rho = [info[leg]["n_waters"] / abs(np.linalg.det(b)) for _, _, b in frames]
            res["density_per_nm3"] = float(np.mean(rho))
        else:
            other = [o for o in info[leg]["oxygens"] if o not in set(info[leg]["placed"])]
            extra = [
                [k, count_in_sphere(x[other], x[info[leg]["anchor"]].mean(0), b, radius)]
                for k, x, b in frames
            ]
            res["uninvited_waters"] = extra  # [state, bulk waters that entered the sphere]
            res["uninvited_fraction"] = float(np.mean([e > 0 for _, e in extra]))
        _json(res, done)
        for f in d.glob("*.nc"):
            f.unlink()
        legs[leg] = res
    result = water_step(legs, c, float(md["temperature_K"]))
    _json(result, run_dir / "water_result.json")
    return [_row(f"t4l_apo.dG_water{n}", f"dG_transfer_bulk_to_cavity_water_{n}", "kcal/mol",
                 result["dG_kcal"], result["sigma_kcal"], result["wall_clock_s"],
                 legs["cavity"]["gpu"])]  # fmt: skip


def water_step(legs: Mapping[str, Mapping[str, Any]], c: Mapping[str, Any],
               temperature_k: float) -> dict[str, Any]:  # fmt: skip
    """Combine the two legs into the step weight; errors as in :func:`abfe.combine`."""
    kt = cw.KB_KJ_MOL_K * temperature_k * KCAL_PER_KJ
    vol = cw.flat_bottom_volume_nm3(c["radius_nm"], c["wall_kj_mol_nm2"], temperature_k)
    sd = {
        k: math.hypot(r["ddF_kT"], abs(r["dF_kT_first_half"] - r["dF_kT_second_half"]) / 2)
        for k, r in legs.items()
    }
    n, rho = int(c["n_waters"]), legs["solvent"]["density_per_nm3"]
    ln = cw.step_log_weight(legs["cavity"]["dF_kT"], legs["solvent"]["dF_kT"], vol, rho, n)
    s = math.hypot(*sd.values())
    return {
        "n_waters": n, "ln_step": ln, "ln_step_sd": s, "dG_kcal": -kt * ln, "sigma_kcal": kt * s,
        "volume_nm3": vol, "density_per_nm3": rho, "leg_sd_kT": sd, "temperature_K": temperature_k,
        "min_neighbour_overlap": {k: r["min_neighbour_overlap"] for k, r in legs.items()},
        "round_trips": {k: r["round_trips"] for k, r in legs.items()},
        "uninvited_fraction": legs["cavity"]["uninvited_fraction"],
        "wall_clock_s": sum(r["wall_clock_s"] for r in legs.values()), "gpu": legs["cavity"]["gpu"],
    }  # fmt: skip


@register(branch="a", system="t4l", level="L3", method="cavity_water_shift")
def l3_shift(cfg: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    """Dry probability of the empty cavity and the shift it puts on every binding dG (CPU)."""
    from mdbench.config import load_config
    from mdbench.config import run_dir as config_run_dir

    steps = []
    for path in cfg["pool"]["source_configs"]:
        f = config_run_dir(load_config(repo_path(path))) / "water_result.json"
        if not f.exists():
            raise FileNotFoundError(f"{f}: run {path} first")
        steps.append(json.loads(f.read_text()))
    if [s["n_waters"] for s in steps] != list(range(1, len(steps) + 1)):
        raise ValueError("pool.source_configs must be waters 1, 2, ... in order")
    t = float(cfg["md"]["temperature_K"])
    if any(s["temperature_K"] != t for s in steps):
        raise ValueError("source runs and pool config differ in temperature")
    kt = cw.KB_KJ_MOL_K * t * KCAL_PER_KJ
    h = cw.hydration([s["ln_step"] for s in steps], [s["ln_step_sd"] for s in steps],
                     int(cfg["pool"]["n_draws"]), int(cfg["pool"]["seed"]))  # fmt: skip
    # The sum over N is truncated: the last count must carry little weight.
    h["last_p_n"] = h["p_n"][-1]
    h["truncation_ok"] = bool(h["p_n"][-1] < float(cfg["pool"]["max_last_p"]))
    h["shift_kcal"], h["shift_kcal_sd"] = kt * h["shift_kT"], kt * h["shift_kT_sd"]
    h["steps"] = steps
    _json(h, run_dir / "shift.json")
    wall, gpu = sum(s["wall_clock_s"] for s in steps), steps[0]["gpu"]
    return [
        _row("t4l_apo.p_dry", "cavity_dry_probability", "fraction", h["p_dry"], h["p_dry_sd"],
             wall, gpu),
        _row("t4l_apo.dG_bind_shift", "binding_dG_shift_from_cavity_hydration", "kcal/mol",
             h["shift_kcal"], h["shift_kcal_sd"], wall, gpu),
    ]  # fmt: skip


__all__ = ["l2_occupancy", "l3_shift", "l3_water", "load_pocket", "place", "water_step"]
