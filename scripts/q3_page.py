"""Build the explainer page for branch A question 3: does water in the T4L cavity matter?

Reads the prepared benzene complex (always there), results/a.parquet for the yardsticks, and
the question-3 runs if they exist. A run that has not finished leaves its panel empty, with
the config that fills it; nothing is estimated in its place. Rebuild after each run.

    PYTHONPATH=src micromamba run -n mdbench-md python scripts/q3_page.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mdbench import REPO_ROOT
from mdbench.branch_a import cavity
from mdbench.config import load_config, run_dir

TEMPLATE = Path(__file__).with_name("q3_page.template.html")
OUT = REPO_ROOT / "reports" / "a_q3_cavity_water.html"
KCAL_PER_KJ = 1 / 4.184
SHELL_A = 8.5  # protein heavy atoms drawn within this of the cavity centre
RUNS = {
    "apo": ("a_t4l_l2_cavity_apo", "l2_occupancy.json", "mdbench-md", "~3.5 h"),
    "bound": ("a_t4l_l2_cavity_benzene", "l2_occupancy.json", "mdbench-md", "~2.3 h"),
    **{
        f"water{n}": (f"a_t4l_l3_cavity_water{n}", "water_result.json", "mdbench-fe", "~4.5 h")
        for n in range(1, 5)
    },
    "shift": ("a_t4l_l3_cavity_shift", "shift.json", "mdbench-md", "seconds, after waters 1-4"),
}


def finished(name: str) -> dict | None:
    """The summary a finished run wrote, or None."""
    cfg = load_config(REPO_ROOT / "configs" / f"{RUNS[name][0]}.yml")
    f = run_dir(cfg) / RUNS[name][1]
    if not f.exists():
        return None
    data = json.loads(f.read_text())
    if RUNS[name][1] == "l2_occupancy.json":
        for start, d in data["starts"].items():
            for k, _ in enumerate(d["replicates"]):
                z = np.load(run_dir(cfg) / f"start_{start}" / f"rep_{k}" / "occupancy.npz")
                step = max(1, len(z["time_ps"]) // 150)
                d["replicates"][k]["trace"] = [
                    (z["time_ps"][::step] / 1000).round(3).tolist(),
                    z["n_waters"][::step].tolist(),
                ]
    return data


def scene() -> dict:
    """Pocket heavy atoms, benzene and four modelled water sites (0.01 A, cavity centred)."""
    cfg = load_config(REPO_ROOT / "configs/a_t4l_l2_cavity_apo.yml")
    radius = float(cfg["cavity"]["radius_nm"])
    p = cavity.load_pocket(cfg, keep_ligand=True)
    atoms = list(p["topology"].atoms())
    centre = p["xyz"][p["anchor"]].mean(0)
    n_host = min(set(p["solute"]) - {a.index for a in atoms if a.residue.chain.id == "A"})
    heavy = [i for i in p["solute"] if atoms[i].element.symbol != "H"]
    rel = (p["xyz"] - centre) * 10
    host = [i for i in heavy if i < n_host and np.linalg.norm(rel[i]) < SHELL_A]
    lig = [i for i in heavy if i >= n_host]

    def bonds(idx: list[int]) -> list[list[int]]:
        x = rel[idx]
        d = np.linalg.norm(x[:, None] - x[None], axis=2)
        return [[i, j] for i in range(len(idx)) for j in range(i + 1, len(idx)) if d[i, j] < 1.9]

    def ints(x: np.ndarray) -> list[int]:
        return np.rint(x * 100).astype(int).ravel().tolist()

    apo = cavity.load_pocket(cfg, keep_ligand=False)
    xyz, moved = cavity.place(apo, 4, radius)
    return {
        "host": {"xyz": ints(rel[host]), "bonds": bonds(host),
                 "el": [atoms[i].element.symbol for i in host],
                 "a99": [int(atoms[i].residue.index == residue_99(atoms, p["anchor"]))
                         for i in host]},
        "ligand": {"xyz": ints(rel[lig]), "bonds": bonds(lig)},
        "waters": [ints((xyz[w] - centre) * 10) for w in moved],
        "radius_A": radius * 10,
    }  # fmt: skip


def residue_99(atoms: list, anchor: list[int]) -> int:
    """Topology index of ALA 99, checked by name (the PDB keeps the crystal numbering)."""
    hit = {a.residue.index for a in atoms if a.residue.id == "99" and a.residue.name == "ALA"
           and a.residue.chain.id == "A"}  # fmt: skip
    if len(hit) != 1:
        raise ValueError(f"expected one ALA 99, found {hit}")
    return hit.pop()


def yardsticks() -> dict:
    """What a shift has to be compared with, from the T4L rows already in results/."""
    df = pd.read_parquet(REPO_ROOT / "results/a.parquet")
    df = df[df.system.str.startswith("t4l_") & df.reference.notna()]
    ref = df.groupby("system").reference.first()
    null = df[df.method == "null_heavy_atom_count"].set_index("system")
    vina = df[df.method == "vina_rigid_ensemble"].set_index("system")

    def rmse(x: pd.DataFrame) -> float:
        return float(np.sqrt(np.mean((x.prediction - x.reference) ** 2)))

    return {"n": len(ref), "range": float(np.ptp(ref)), "rmse_null": rmse(null),
            "rmse_vina": rmse(vina), "noise": 0.4,
            "ref": {k.removeprefix("t4l_"): float(v) for k, v in ref.items()}}  # fmt: skip


def main() -> None:
    runs = {k: finished(k) for k in RUNS}
    t = float(load_config(REPO_ROOT / "configs/a_t4l_l3_cavity_shift.yml")["md"]["temperature_K"])
    data = {
        "scene": scene(),
        "yard": yardsticks(),
        "runs": runs,
        "todo": {k: {"config": v[0], "env": v[2], "time": v[3]} for k, v in RUNS.items()},
        "kT_kcal": cavity.cw.KB_KJ_MOL_K * t * KCAL_PER_KJ,
    }
    OUT.write_text(
        TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    )
    print("finished:", [k for k, v in runs.items() if v] or "none", "| empty:",
          [k for k, v in runs.items() if not v])  # fmt: skip
    print(OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
