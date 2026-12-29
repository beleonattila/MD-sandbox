"""Ketosteroid isomerase preparation for branch D (not a results-producing run)::

    python -m mdbench.branch_d.ksi_prep configs/d_ksi_prep.yml [variant ...]

One prepared system per variant of ``data/experimental/ksi_field_vs_barrier.yml``:

1. **Structure.** 5KP4 (pKSI + 19-nortestosterone, 1.71 A). The ligand (6VW = 19-NT) is
   present in chain B only, so chain B is the subunit prepared and its ligand copy is the
   vibrational probe. **The dimer partner is not kept.** The biological unit is a dimer
   and the source attributes roughly half of the field to the protein architecture beyond
   the two hydrogen bonds, so the missing subunit is a known, documented limitation of
   the predicted field, not a neutral simplification. Keeping it needs a multi-chain
   version of :func:`mdbench.branch_a.t4l_prep.prepare_protein`.
2. **Variants.** Point mutations are applied by PDBFixer (``applyMutations``) to the
   wild-type structure; side chains are rebuilt, the backbone is not relaxed.
3. **Protein.** PDBFixer on the kept chains: heterogens and crystal waters removed, missing
   residues within the chain and missing atoms added, hydrogens by OpenMM Modeller.
4. **Build.** OpenFF Sage 2.3.0 (ligand, NAGL charges) + ff14SB port (protein), TIP3P,
   NaCl, via :func:`mdbench.branch_a.cb7_prep.build_guest` — the same builder branch A
   uses, so the force field and solvation choices are identical across branches.

The field engine needs per-atom charges, which come from the serialised OpenMM system, so
both L1 (static, crystal geometry) and L2 (short MD) use this preparation.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mdbench import get_code_version
from mdbench.branch_a.cb7_prep import build_guest
from mdbench.branch_a.t4l_prep import _atoms, prepare_protein
from mdbench.branch_c.adk import _NoAliasDumper, parse_pdb_header, repo_path, sha256_file

#: Residue name of 19-nortestosterone in 5KP4.
LIGAND_RESNAME = "6VW"


def load_ground_truth(path: str | Path) -> dict[str, Any]:
    """The KSI reference file as a dict."""
    return yaml.safe_load(repo_path(path).read_text())


def ligand_atoms(path: Path, chain: str, resname: str) -> tuple[list[dict], dict[str, Any]]:
    """Heavy atoms of the ligand copy in ``chain`` (first altloc); returns (atoms, record)."""
    groups: dict[int, list[dict]] = {}
    for a in _atoms(path, chain):
        if a["resname"] == resname and a["element"] != "H":
            groups.setdefault(a["resseq"], []).append(a)
    if not groups:
        raise ValueError(f"{path.name}: no {resname} in chain {chain}")
    if len(groups) > 1:
        raise ValueError(f"{path.name}: {len(groups)} copies of {resname} in chain {chain}")
    resseq, atoms = next(iter(groups.items()))
    return atoms, {"resname": resname, "chain": chain, "resseq": resseq, "n_heavy": len(atoms)}


def probe_bond_atom_names(atoms: list[dict], names: Mapping[str, str]) -> dict[str, int]:
    """Indices, within the ligand atom list, of the probe bond's two atoms."""
    by_name = {a["name"]: i for i, a in enumerate(atoms)}
    missing = [n for n in names.values() if n not in by_name]
    if missing:
        raise ValueError(f"probe atoms {missing} not in the ligand; have {sorted(by_name)}")
    return {k: by_name[v] for k, v in names.items()}


def ligand_from_template(heavy: list[dict], smiles: str, xyz: np.ndarray) -> tuple[Any, dict]:
    """RDKit ligand with bond orders from ``smiles``, stereochemistry read from the pose.

    :func:`mdbench.branch_a.t4l_prep.ligand_rdkit` is not reused because it never assigns
    stereochemistry from the 3D coordinates: branch A's ligands are achiral, 19-NT has six
    stereocentres, and its equality check then fails on the missing ``@`` tags. Here the
    stereochemistry is perceived from the crystal pose and **required** to match the
    deposited SMILES; a mismatch is a real disagreement between the coordinates and the
    chemical component definition, so it raises instead of being quietly accepted.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds
    from rdkit.Geometry import Point3D

    template = Chem.MolFromSmiles(smiles)
    if template is None:
        raise ValueError(f"template SMILES does not parse: {smiles}")
    if template.GetNumAtoms() != len(heavy):
        raise ValueError(
            f"template has {template.GetNumAtoms()} heavy atoms, the pose has {len(heavy)}"
        )
    rw = Chem.RWMol()
    for a in heavy:
        rw.AddAtom(Chem.Atom(a["element"].capitalize()))
    conf = Chem.Conformer(len(heavy))
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(*map(float, p)))
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)
    rdDetermineBonds.DetermineConnectivity(mol)
    mol = AllChem.AssignBondOrdersFromTemplate(template, mol)
    for a in mol.GetAtoms():
        a.SetNoImplicit(False)
        a.SetNumRadicalElectrons(0)
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    got = Chem.MolToSmiles(Chem.RemoveHs(mol))
    want = Chem.MolToSmiles(template)
    if got != want:
        raise RuntimeError(
            "ligand perception disagrees with the deposited chemistry:\n"
            f"  from the crystal pose: {got}\n  from the template SMILES: {want}"
        )
    with_h = Chem.AddHs(mol, addCoords=True)
    return with_h, {
        "smiles_from_pose": got,
        "n_heavy": len(heavy),
        "n_atoms_with_h": with_h.GetNumAtoms(),
        "stereo_source": "perceived from the deposited coordinates and checked against the "
        "RCSB chemical component SMILES",
    }


def apply_mutations(raw: Path, chains: list[str], mutations: list[str], out: Path) -> dict:
    """Write ``raw`` with ``mutations`` (``TYR-16-PHE``) applied to every kept chain."""
    from pdbfixer import PDBFixer

    fixer = PDBFixer(filename=str(raw))
    applied: dict[str, list[str]] = {}
    if mutations:
        for ch in chains:
            fixer.applyMutations(list(mutations), ch)
            applied[ch] = list(mutations)
    from openmm.app import PDBFile

    with out.open("w") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)
    return {"mutations_applied": applied, "source": str(raw.name)}


def _keep_chains(raw: Path, chains: list[str], out: Path) -> None:
    """Copy ``raw`` keeping only ATOM/HETATM/TER records of ``chains`` (plus END)."""
    keep = set(chains)
    lines = []
    for ln in raw.read_text().splitlines():
        if ln.startswith(("ATOM", "HETATM", "TER")):
            if ln[21] in keep:
                lines.append(ln)
        elif ln.startswith(("CRYST1", "SSBOND", "LINK")):
            lines.append(ln)
    lines.append("END")
    out.write_text("\n".join(lines) + "\n")


def run_prep(config_path: str | Path, only: list[str] | None = None) -> Path:
    """Prepare every KSI variant; write the preparation record."""
    import openff.interchange
    import openff.toolkit
    import openmm
    import rdkit
    from openff.toolkit import Molecule, Topology
    from rdkit import Chem

    prep = yaml.safe_load(Path(config_path).read_text())["prep"]
    gt = load_ground_truth(prep["ground_truth"])
    variants = {
        k: v
        for k, v in gt["variants"].items()
        if (not only or k in only) and (not prep.get("variants") or k in prep["variants"])
    }
    if not variants:
        raise ValueError("no variants selected")
    raw = repo_path(prep["raw_pdb"])
    out_root = repo_path(prep["out_dir"])
    chains = list(prep["chains"])
    lig_chain = str(prep["ligand_chain"])
    t0 = time.perf_counter()
    records: dict[str, Any] = {}

    for vid, var in variants.items():
        t1 = time.perf_counter()
        out = out_root / vid
        out.mkdir(parents=True, exist_ok=True)
        rec: dict[str, Any] = {
            "description": var.get("description"),
            "mutations": list(var.get("mutations") or []),
            "source_entry": prep["pdb_id"],
            "source_sha256": sha256_file(raw),
            "source_header": {
                k: parse_pdb_header(raw)[k] for k in ("id_code", "resolution_A", "ligands")
            },
        }
        # Ligand: taken from the wild-type crystal pose, unchanged by the mutation.
        heavy, lrec = ligand_atoms(raw, lig_chain, prep["ligand_resname"])
        rec["ligand"] = lrec
        bond = probe_bond_atom_names(heavy, prep["probe_bond"])
        rec["probe_bond_ligand_indices"] = bond
        rec["probe_bond_atom_names"] = dict(prep["probe_bond"])
        xyz = np.array([a["xyz"] for a in heavy])
        lig, lig_rec = ligand_from_template(heavy, prep["ligand_smiles"], xyz)
        rec["ligand"].update(lig_rec)
        rec["ligand_smiles"] = Chem.MolToSmiles(Chem.RemoveHs(lig))

        # Protein: keep the biological unit's chains, apply mutations, then fix and protonate.
        kept = out / "kept_chains.pdb"
        _keep_chains(raw, chains, kept)
        mutated = out / "mutated.pdb"
        rec["variant_build"] = apply_mutations(kept, chains, rec["mutations"], mutated)
        prot_pdb = out / "protein.pdb"
        rec["protein"] = prepare_protein(mutated, chains, prep, prot_pdb)
        subunits = list(Topology.from_pdb(str(prot_pdb)).molecules)
        if len(subunits) != len(chains):
            raise ValueError(
                f"{vid}: {len(chains)} chains kept but the prepared PDB holds "
                f"{len(subunits)} molecules; a chain break would split one"
            )
        n_protein = sum(m.n_atoms for m in subunits)
        ligand = Molecule.from_rdkit(lig, allow_undefined_stereo=True)
        rec["build"] = build_guest(vid, subunits, ligand, prep, out)
        rec["probe_bond_complex_indices"] = {
            k: n_protein + v for k, v in bond.items()
        }  # ligand atoms follow every protein chain in the complex topology
        rec["wall_clock_s"] = round(time.perf_counter() - t1, 1)
        records[vid] = rec
        print(
            f"[prep] {vid}: complex {rec['build']['complex']['n_atoms']} atoms, "
            f"{rec['wall_clock_s']} s",
            flush=True,
        )

    record = {
        "_note": "Generated by `python -m mdbench.branch_d.ksi_prep configs/d_ksi_prep.yml`. "
        "Do not edit by hand; edit the prep config and regenerate.",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_version": get_code_version(),
        "wall_clock_s": round(time.perf_counter() - t0, 1),
        "tools": {
            "openmm": openmm.__version__,
            "pdbfixer": metadata.version("pdbfixer"),
            "openff-toolkit": openff.toolkit.__version__,
            "openff-interchange": openff.interchange.__version__,
            "rdkit": rdkit.__version__,
        },
        "inputs": prep,
        "decisions": {
            "structure": "5KP4, pKSI with 19-nortestosterone bound (1.71 A). The ligand is "
            "present in chain B only; that copy is the vibrational probe.",
            "oligomer": f"chains {chains} of the A+B dimer that REMARK 350 gives as the "
            "biological unit. The source attributes about half the field to the protein "
            "beyond the two active-site hydrogen bonds, so a single subunit biases the "
            "field by an unknown amount; compare the two preparations rather than "
            "assuming either.",
            "mutants": "built from the wild-type structure with PDBFixer applyMutations "
            "(side chain rebuilt, backbone unrelaxed). No crystal structure of the mutant "
            "complexes was used, so a mutant's predicted field carries modelling error "
            "that the wild type does not.",
            "waters": "all crystal waters removed. This is a choice the source flags as "
            "material for Tyr16Ser, where a cavity may admit water (source ref 18).",
            "protonation": f"OpenMM Modeller at pH {prep['ph']}; no pKa calculation. The "
            "catalytic Asp40 is left in its standard (charged) state, which is a modelling "
            "choice: the general-base mechanism implies it is protonated in part of the "
            "cycle.",
            "forcefield": "ff14SB (OpenFF port) for the protein, Sage 2.3.0 with NAGL "
            "charges for the ligand, TIP3P, Joung-Cheatham ions -- identical to branch A.",
            "field_charges": "the per-atom charges used by the field engine are the force "
            "field's fixed point charges. They are not polarisable, which is precisely the "
            "limitation branch D is testing.",
        },
        "variants": records,
    }
    out_path = repo_path(prep["record"])
    with out_path.open("w") as fh:
        fh.write("# Ketosteroid isomerase preparation record (generated; see _note).\n")
        yaml.dump(record, fh, Dumper=_NoAliasDumper, sort_keys=False, width=100)
    return out_path


def main(argv: list[str]) -> int:
    """``python -m mdbench.branch_d.ksi_prep <prep.yml> [variant ...]``."""
    if not argv:
        print(__doc__)
        return 2
    print(f"[prep] record -> {run_prep(argv[0], argv[1:] or None)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
