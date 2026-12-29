"""Chorismate mutase (BsCM) structure survey for branch D::

    python -m mdbench.branch_d.cm_prep configs/d_cm_prep.yml

**This is a survey, not a build.** It inspects the committed crystal structures, records
what a simulation-ready system would need, and writes ``systems/cm/prep.yml``. It stops
short of parameterising and solvating, because the active site of BsCM sits at the
interface between two subunits of the homotrimer: a single-chain preparation would place
the ligand against vacuum where half its contacts should be, and
:func:`mdbench.branch_a.t4l_prep.prepare_protein` keeps one chain only. Building this
system needs a multi-chain preparation that does not exist in the repo yet; the survey
records exactly which chains and residues it would have to keep.

What the survey checks, per entry: the chains present, which of them form a trimer, where
the transition-state analogue (TSA) binds, which chains line that site, and whether the
residues branch D cares about (Arg90 above all) are resolved.
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mdbench import get_code_version
from mdbench.branch_a.t4l_prep import _atoms
from mdbench.branch_c.adk import _NoAliasDumper, parse_pdb_header, repo_path, sha256_file


def chains_of(path: Path) -> dict[str, dict[str, Any]]:
    """Per chain: residue count, whether it is protein, and its het residue names."""
    out: dict[str, dict[str, Any]] = {}
    for ln in path.read_text().splitlines():
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        ch = ln[21]
        rec = out.setdefault(ch, {"residues": set(), "het": Counter(), "n_atoms": 0})
        rec["n_atoms"] += 1
        resname = ln[17:20].strip()
        if ln.startswith("ATOM"):
            rec["residues"].add(int(ln[22:26]))
        else:
            rec["het"][resname] += 1
    return {
        ch: {
            "n_protein_residues": len(v["residues"]),
            "residue_range": [min(v["residues"]), max(v["residues"])] if v["residues"] else None,
            "n_atoms": v["n_atoms"],
            "het_residues": dict(v["het"]),
        }
        for ch, v in sorted(out.items())
    }


def ligand_sites(path: Path, resname: str, cutoff_A: float) -> list[dict[str, Any]]:
    """Every copy of ``resname``: its chain, and which chains have atoms within ``cutoff_A``."""
    all_atoms: list[dict[str, Any]] = []
    for ln in path.read_text().splitlines():
        if ln.startswith(("ATOM", "HETATM")) and ln[16] in (" ", "A"):
            all_atoms.append({
                "record": ln[:6].strip(), "chain": ln[21], "resname": ln[17:20].strip(),
                "resseq": int(ln[22:26]), "name": ln[12:16].strip(),
                "xyz": np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]),
            })  # fmt: skip
    prot = [a for a in all_atoms if a["record"] == "ATOM"]
    pxyz = np.array([a["xyz"] for a in prot]) if prot else np.zeros((0, 3))
    sites = []
    copies: dict[tuple[str, int], list[dict]] = {}
    for a in all_atoms:
        if a["resname"] == resname and a["record"] == "HETATM":
            copies.setdefault((a["chain"], a["resseq"]), []).append(a)
    for (ch, seq), atoms in sorted(copies.items()):
        lxyz = np.array([a["xyz"] for a in atoms])
        d = np.linalg.norm(pxyz[:, None] - lxyz[None], axis=2).min(axis=1)
        near = sorted({prot[i]["chain"] for i in np.where(d < cutoff_A)[0]})
        contacts = Counter(
            f"{prot[i]['chain']}:{prot[i]['resname']}{prot[i]['resseq']}"
            for i in np.where(d < cutoff_A)[0]
        )
        sites.append({
            "ligand_chain": ch, "ligand_resseq": seq, "n_atoms": len(atoms),
            "chains_lining_site": near, "interfacial": len(near) > 1,
            "contact_residues": sorted(contacts),
        })  # fmt: skip
    return sites


def residues_present(path: Path, chain: str, wanted: list[int]) -> dict[str, Any]:
    """Which of ``wanted`` residue numbers are resolved in ``chain``, and their names."""
    found = {a["resseq"]: a["resname"] for a in _atoms(path, chain) if a["record"] == "ATOM"}
    return {
        "present": {str(r): found[r] for r in wanted if r in found},
        "missing": [r for r in wanted if r not in found],
    }


def run_survey(config_path: str | Path) -> Path:
    """Survey every configured entry and write the record."""
    prep = yaml.safe_load(Path(config_path).read_text())["prep"]
    t0 = time.perf_counter()
    entries: dict[str, Any] = {}
    for eid, ent in prep["entries"].items():
        path = repo_path(ent["pdb"])
        hdr = parse_pdb_header(path)
        ch = chains_of(path)
        sites = ligand_sites(path, prep["ligand_resname"], float(prep["contact_cutoff_A"]))
        protein_chains = [c for c, v in ch.items() if v["n_protein_residues"] > 50]
        entries[eid] = {
            "pdb": str(ent["pdb"]),
            "sha256": sha256_file(path),
            "header": {k: hdr[k] for k in ("id_code", "resolution_A", "ligands")},
            "n_protein_chains": len(protein_chains),
            "protein_chains": protein_chains,
            "chains": ch,
            "ligand_sites": sites,
            "catalytic_residues": {
                c: residues_present(path, c, list(prep["catalytic_residues"]))
                for c in protein_chains[: int(prep["survey_chains"])]
            },
        }
        print(
            f"[survey] {eid}: {len(protein_chains)} protein chains, "
            f"{len(sites)} x {prep['ligand_resname']}, "
            f"interfacial sites: {sum(s['interfacial'] for s in sites)}",
            flush=True,
        )

    record = {
        "_note": "Generated by `python -m mdbench.branch_d.cm_prep configs/d_cm_prep.yml`. "
        "A SURVEY, not a prepared system: see the module docstring.",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_version": get_code_version(),
        "wall_clock_s": round(time.perf_counter() - t0, 1),
        "inputs": prep,
        "status": "not built",
        "blocker": "The BsCM active site is interfacial, and the repo's protein "
        "preparation (mdbench.branch_a.t4l_prep.prepare_protein) keeps a single chain. A "
        "multi-chain preparation is required before any branch D chorismate mutase level "
        "can run. Nothing here is simulation-ready.",
        "decisions_still_open": {
            "oligomer": "keep one trimer (3 chains) around the chosen site; 2CHT holds 4 "
            "trimers in the asymmetric unit and 1DBF is the higher-resolution entry.",
            "ligand": "TSA is the endo-oxabicyclic transition-state analogue, not the "
            "substrate. An L3 PMF needs chorismate itself, built and parameterised, with "
            "the TSA pose only as the starting geometry.",
            "reaction_coordinate": "not chosen. The Claisen rearrangement makes and breaks "
            "C-O and C-C bonds, so a classical force field cannot follow it: L3 needs a "
            "restrained PMF along a bond-distance difference with a reactive treatment, or "
            "it is not a reaction path at all. This is the main unresolved design question.",
            "protonation": "chorismate carries two carboxylates; Arg90 and Arg7 are the "
            "residues most discussed as their counter-charges. pH and protonation states "
            "must be set explicitly.",
            "qm_region": "for L4 (GFN2-xTB), the ligand alone (~24 atoms) is the obvious "
            "region; whether Arg90 must be included is an open question.",
        },
        "entries": entries,
    }
    out = repo_path(prep["record"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write("# Chorismate mutase structure survey (generated; see _note).\n")
        yaml.dump(record, fh, Dumper=_NoAliasDumper, sort_keys=False, width=100)
    return out


def main(argv: list[str]) -> int:
    """``python -m mdbench.branch_d.cm_prep <prep.yml>``."""
    if not argv:
        print(__doc__)
        return 2
    print(f"[survey] record -> {run_survey(argv[0])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
