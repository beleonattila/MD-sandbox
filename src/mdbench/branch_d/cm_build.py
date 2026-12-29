"""Chorismate mutase preparation for branch D (not a results-producing run)::

    python -m mdbench.branch_d.cm_build configs/d_cm_build.yml

One prepared system: the *Bacillus subtilis* chorismate mutase trimer with the deposited
transition-state analogue in one site.

1. **Structure.** 2CHT (BsCM + TSA, 2.20 A). The asymmetric unit holds four trimers; one
   trimer is kept, the one carrying the chosen site. ``systems/cm/prep.yml`` recorded that
   choice before anything was built, and the survey confirms the grouping: the twelve sites
   fall into four disjoint triples, A/B/C, D/E/F, G/H/I and J/K/L, each with three sites.
2. **Site.** The active site is **interfacial** - every site is lined by two chains - so a
   single subunit cannot be used, which is why this needed multi-chain preparation. TSA A203
   sits at the A/C interface; the other two sites of the trimer are left empty.
3. **Ligand.** TSA is the *endo*-oxabicyclic transition-state analogue, not the substrate, so
   nothing built here is a reaction path. See ``intent/D-enzymatic-properties.md``: the
   reaction coordinate is still the unresolved design question, and an L3 PMF needs chorismate
   itself. This preparation is the structural prerequisite either way, since the TSA pose is
   the starting geometry for building chorismate into the site.
4. **Protonation.** Built as the **dianion**: both carboxylates deprotonated. The deposited
   chemical component is the neutral diacid (formal charge 0), so this is a deliberate
   departure from it, recorded in ``prep.ligand_smiles``. Chorismate and its analogues bind as
   the dianion at neutral pH, and the site supplies the counter-charges (Arg7 and Arg90 of one
   chain, Arg63 and Lys60 of the other, all within contact distance in the survey).
5. **Build.** The same builder as every other branch: OpenFF Sage 2.3.0 with NAGL charges for
   the ligand, the ff14SB port for the protein, TIP3P, NaCl, via
   :func:`mdbench.branch_a.cb7_prep.build_guest`.

No reference value is attached and no row is produced: this writes a system and its record.
"""

from __future__ import annotations

import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mdbench import get_code_version
from mdbench.branch_a.cb7_prep import build_guest
from mdbench.branch_a.t4l_prep import prepare_protein
from mdbench.branch_c.adk import _NoAliasDumper, parse_pdb_header, repo_path, sha256_file
from mdbench.branch_d.ksi_prep import _keep_chains, ligand_atoms, ligand_from_template


def _contacts(out: Path, rec: dict[str, Any], cutoff_A: float) -> dict[str, float]:
    """Protein residues within ``cutoff_A`` of the ligand, as ``chain:RESnnn -> distance``.

    Recorded because the claim that matters about this site is that it is **interfacial**: if
    only one chain turns up here, the wrong trimer or the wrong site was kept.
    """
    from openmm import unit

    from mdbench.branch_a.cb7_prep import FILES
    from mdbench.branch_c.adk import read_pdb

    pdb = read_pdb(out / FILES["complex_pdb"])
    x = np.asarray(pdb.positions.value_in_unit(unit.angstrom))
    n_prot = int(rec["n_protein_atoms"])
    n_lig = int(rec["build"]["vacuum"]["n_atoms"]) - n_prot
    lig = np.arange(n_prot, n_prot + n_lig)
    near: dict[str, float] = {}
    for a in list(pdb.topology.atoms())[:n_prot]:
        r = float(np.min(np.linalg.norm(x[lig] - x[a.index], axis=1)))
        if r < cutoff_A:
            k = f"{a.residue.chain.id}:{a.residue.name}{a.residue.id}"
            near[k] = round(min(near.get(k, 9e9), r), 2)
    return dict(sorted(near.items(), key=lambda kv: kv[1]))


def run_build(config_path: str | Path) -> Path:
    """Prepare the chorismate mutase trimer; write the preparation record."""
    import openff.interchange
    import openff.toolkit
    import openmm
    import rdkit
    from openff.toolkit import Molecule, Topology
    from rdkit import Chem

    prep = yaml.safe_load(Path(config_path).read_text())["prep"]
    raw = repo_path(prep["raw_pdb"])
    out = repo_path(prep["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    chains = list(prep["chains"])
    t0 = time.perf_counter()
    rec: dict[str, Any] = {
        "source_entry": prep["pdb_id"],
        "source_sha256": sha256_file(raw),
        "source_header": {
            k: parse_pdb_header(raw)[k] for k in ("id_code", "resolution_A", "ligands")
        },
        "chains_kept": chains,
        "ligand_site": f"{prep['ligand_chain']}{prep['ligand_resseq']}",
        "sites_left_empty": list(prep.get("sites_left_empty") or []),
    }

    heavy, lrec = ligand_atoms(raw, str(prep["ligand_chain"]), prep["ligand_resname"])
    rec["ligand"] = lrec
    xyz = np.array([a["xyz"] for a in heavy])
    lig, lig_rec = ligand_from_template(heavy, prep["ligand_smiles"], xyz)
    rec["ligand"].update(lig_rec)
    rec["ligand_smiles"] = Chem.MolToSmiles(Chem.RemoveHs(lig))
    rec["ligand_formal_charge"] = int(Chem.GetFormalCharge(lig))
    rec["ligand_charge_note"] = (
        "the deposited component TSA is the neutral diacid; built here as the dianion"
    )

    kept = out / "kept_chains.pdb"
    _keep_chains(raw, chains, kept)
    prot_pdb = out / "protein.pdb"
    rec["protein"] = prepare_protein(kept, chains, prep, prot_pdb)
    subunits = list(Topology.from_pdb(str(prot_pdb)).molecules)
    if len(subunits) != len(chains):
        raise ValueError(
            f"{len(chains)} chains kept but the prepared PDB holds {len(subunits)} "
            "molecules; a chain break would split one"
        )
    rec["n_protein_atoms"] = sum(m.n_atoms for m in subunits)
    ligand = Molecule.from_rdkit(lig, allow_undefined_stereo=True)
    rec["build"] = build_guest(str(prep["name"]), subunits, ligand, prep, out)
    rec["ligand_first_atom_index"] = rec["n_protein_atoms"]
    rec["interface_contacts_4A"] = _contacts(out, rec, 4.0)
    if len({k.split(":")[0] for k in rec["interface_contacts_4A"]}) < 2:
        raise ValueError("only one chain lines the site; the wrong trimer or site was kept")
    rec["wall_clock_s"] = round(time.perf_counter() - t0, 1)
    b = rec["build"]["complex"]
    print(
        f"  {prep['name']}: {b['n_atoms']} atoms, {b['n_waters']} waters, "
        f"net charge {b['net_charge_e']:+.2f} e  {rec['wall_clock_s']}s"
    )

    record = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_version": get_code_version(),
        "config": str(Path(config_path)),
        "prep": prep,
        "versions": {
            "openmm": openmm.__version__,
            "openff.toolkit": openff.toolkit.__version__,
            "openff.interchange": openff.interchange.__version__,
            "rdkit": rdkit.__version__,
            "pdbfixer": metadata.version("pdbfixer"),
        },
        "system": rec,
    }
    rpath = repo_path(prep["record"])
    rpath.write_text(yaml.dump(record, Dumper=_NoAliasDumper, sort_keys=False, width=100))
    print(f"[cm_build] record -> {rpath}")
    return rpath


if __name__ == "__main__":  # pragma: no cover
    run_build(sys.argv[1])
