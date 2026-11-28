"""Compact 3D coordinates of every branch A system for the primer's 3D gallery.

python3 scripts/primer/extract_structures.py   # writes scripts/primer/branch-a.structures.json

Coordinates come from the prepared complexes the simulations start from
(systems/{cb7,t4l}/prepared/<id>/complex.pdb.gz), with water and ions dropped:

- CB7: the host (all 126 atoms) and the guest in its starting pose, hydrogens kept.
- T4L L99A: per ligand, its own receptor structure, backbone (N, CA, C, O) for the cartoon
  plus heavy-atom side chains within 8 Å of the ligand, and the ligand with hydrogens.

Layout: ``cb7.host`` once (the host is rigid: each complex is superimposed on the first host
by a least-squares fit, and its guest moves with it),
``cb7.guests[id]``, ``t4l[id].protein`` as residues ``[resname, resid, [[atom, x, y, z], ...]]``
and ``t4l[id].ligand``. Small molecules are ``[element, x, y, z]`` lists. Coordinates are
centred on the CB7 cavity or on the T4L ligand, rounded to 0.01 Å (small molecules) or
0.1 Å (protein).
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("branch-a.structures.json")


def atoms(pdb_gz: Path) -> list[dict]:
    out = []
    with gzip.open(pdb_gz, "rt") as fh:
        for ln in fh:
            if ln.startswith(("ATOM", "HETATM")):
                name = ln[12:16].strip()
                el = ln[76:78].strip() or name.lstrip("0123456789")[:1]
                out.append(
                    {
                        "name": name,
                        "res": ln[17:20].strip(),
                        "resid": int(ln[22:26]),
                        "el": el.capitalize(),
                        "xyz": (float(ln[30:38]), float(ln[38:46]), float(ln[46:54])),
                    }
                )
    return out


def centroid(sel: list[dict]) -> tuple[float, float, float]:
    n = len(sel)
    return tuple(sum(a["xyz"][i] for a in sel) / n for i in range(3))


def small(sel: list[dict], c) -> list:
    return [[a["el"], *(round(a["xyz"][i] - c[i], 2) for i in range(3))] for a in sel]


def residues(sel: list[dict], c) -> list:
    out: list = []
    for a in sel:
        if not out or out[-1][1] != a["resid"]:
            out.append([a["res"], a["resid"], []])
        out[-1][2].append([a["name"], *(round(a["xyz"][i] - c[i], 1) for i in range(3))])
    return out


def main() -> None:
    exp = ROOT / "data/experimental"
    cb7_gt = yaml.safe_load((exp / "cb7_binding_dG.yml").read_text())["guests"]
    t4l_gt = yaml.safe_load((exp / "t4l_l99a_binding_dG.yml").read_text())["ligands"]
    doc: dict = {"cb7": {"host": None, "guests": {}}, "t4l": {}}
    ref, worst = None, 0.0
    for gid in cb7_gt:
        d = ROOT / "systems/cb7/prepared" / gid
        at = atoms(d / "complex.pdb.gz")
        idx = json.loads((d / "indices.json").read_text())["complex"]
        host = [at[i] for i in idx["host"]]
        guest = [at[i] for i in idx["guest"]]
        hx = np.array([a["xyz"] for a in host])
        gx = np.array([a["xyz"] for a in guest])
        c = hx.mean(axis=0)
        hx, gx = hx - c, gx - c
        if ref is None:
            ref = hx
        else:  # Kabsch: rotate this host onto the reference host, the guest with it
            u, _, vt = np.linalg.svd(hx.T @ ref)
            d = np.sign(np.linalg.det(u @ vt))
            rot = u @ np.diag([1.0, 1.0, d]) @ vt
            hx, gx = hx @ rot, gx @ rot
            rmsd = float(np.sqrt(((hx - ref) ** 2).sum(axis=1).mean()))
            assert rmsd < 1.0, f"{gid}: host RMSD {rmsd:.2f} A after the fit"
            worst = max(worst, rmsd)
        for a, x in zip(host, hx, strict=True):
            a["xyz"] = tuple(x)
        for a, x in zip(guest, gx, strict=True):
            a["xyz"] = tuple(x)
        zero = (0.0, 0.0, 0.0)
        if doc["cb7"]["host"] is None:
            doc["cb7"]["host"] = small(host, zero)
        doc["cb7"]["guests"][gid] = small(guest, zero)
    for lid in t4l_gt:
        d = ROOT / "systems/t4l/prepared" / lid
        at = atoms(d / "complex.pdb.gz")
        idx = json.loads((d / "indices.json").read_text())["complex"]
        guest = [at[i] for i in idx["guest"]]
        gset = set(idx["guest"])
        c = centroid(guest)
        prot = []
        for i in idx["host"]:
            if i in gset:
                continue
            a = at[i]
            if a["el"] == "H":
                continue
            near = math.dist(a["xyz"], c) < 8.0
            if a["name"] in ("N", "CA", "C", "O") or near:
                prot.append(a)
        doc["t4l"][lid] = {"protein": residues(prot, c), "ligand": small(guest, c)}
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    print(OUT, f"{OUT.stat().st_size / 1024:.0f} KB; CB7 host fit RMSD up to {worst:.2f} A")


if __name__ == "__main__":
    main()
