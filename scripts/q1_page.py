"""Build the explainer page for branch A question 1: does MM/GBSA (L2) beat docking (L1)?

Reads results/a.parquet and, for the animation, the L1 poses and L2 trajectories in
runs/a (disposable, so the page cannot be rebuilt after ``make clean-runs``). Nothing is
simulated and no result is written.

    micromamba run -n mdbench-md python scripts/q1_page.py
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
import yaml
from rdkit import Chem
from scipy.stats import spearmanr

from mdbench import REPO_ROOT
from mdbench.branch_a.common import score_a
from mdbench.branch_a.ladder import read_solute_frames

L0, L1 = "null_heavy_atom_count", "vina_rigid_ensemble"
L2, L2IE = "mmgbsa_obc2", "mmgbsa_obc2_ie"
METHODS = {"L0": L0, "L1": L1, "L2": L2, "L2ie": L2IE}
SHOWN = ["cb7_s1_g23", "cb7_s1_g1", "cb7_s1_g5", "cb7_s1_g17"]  # guests in the 3D viewer
N_HOST, STRIDE, N_BOOT = 126, 2, 1000
SERIES = ["cb7", "cb7_s1", "cb7_s2", "t4l"]
TEMPLATE = Path(__file__).with_name("q1_page.template.html")
OUT = REPO_ROOT / "reports" / "a_q1_l1_vs_l2.html"


def in_series(system: str, series: str) -> bool:
    return system == series or system.startswith(series + "_")


def delta_rho(df: pd.DataFrame, series: str, method: str) -> dict[str, float]:
    """Paired bootstrap of rho(method) - rho(L1), same resamples as the scorer."""
    sub = df[df.system.map(lambda s: in_series(s, series))]
    tab = sub.pivot_table(index="system", columns="method", values="prediction")
    ref = sub.groupby("system").reference.first().loc[tab.index].to_numpy()
    a, b = tab[method].to_numpy(), tab[L1].to_numpy()
    key = zlib.crc32(f"across_systems|{'|'.join(sorted(tab.index))}".encode())
    rng = np.random.default_rng([0, key])

    def diff(i: np.ndarray) -> float:
        return spearmanr(a[i], ref[i]).statistic - spearmanr(b[i], ref[i]).statistic

    boots = np.array([diff(rng.integers(0, len(ref), len(ref))) for _ in range(N_BOOT)])
    boots = boots[np.isfinite(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"d": diff(np.arange(len(ref))), "lo": lo, "hi": hi, "n": len(ref)}


def kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(R, mobile centroid, target centroid) with ``(x - cm) @ R + ct`` best onto target."""
    cm, ct = mobile.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((mobile - cm).T @ (target - ct))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return u @ vt, cm, ct


def molecules() -> dict:
    """Heavy-atom host, docked poses, MD frames and per-frame energies, in one frame (A)."""
    run_l2 = next((REPO_ROOT / "runs/a/cb7").glob("L2-mmgbsa_obc2-r0-*"))
    run_l1 = next((REPO_ROOT / "runs/a/cb7").glob("L1-vina_rigid_ensemble-r0-*"))
    sdf = Chem.MolFromMolFile(str(REPO_ROOT / "systems/cb7/raw/host-cb7.sdf"), removeHs=False)
    sdf_xyz = sdf.GetConformer().GetPositions()
    sdf_heavy = [a.GetIdx() for a in sdf.GetAtoms() if a.GetSymbol() != "H"]

    # Reference orientation: the SDF host with its symmetry axis along z.
    centred = sdf_xyz[sdf_heavy] - sdf_xyz[sdf_heavy].mean(0)
    _, vec = np.linalg.eigh(centred.T @ centred)  # smallest variance is the ring axis
    basis = vec[:, [2, 1, 0]]
    basis[:, 0] *= np.sign(np.linalg.det(basis))
    ref_host = centred @ basis

    def elements(universe: mda.Universe) -> list[str]:
        return [a.element for a in universe.atoms]

    def bonds_of(universe: mda.Universe, keep: list[int], offset: int) -> list[list[int]]:
        new = {old: k for k, old in enumerate(keep)}
        return [
            [new[int(i)] - offset, new[int(j)] - offset]
            for i, j in universe.bonds.indices
            if int(i) in new and int(j) in new and new[int(i)] >= offset and new[int(j)] >= offset
        ]

    def ints(x: np.ndarray) -> list[int]:
        return np.rint(x * 100).astype(int).ravel().tolist()  # 0.01 A units

    host, guests = None, {}
    for gid in SHOWN:
        rep = run_l2 / gid / "rep_0"
        u = mda.Universe(str(rep / "topology.pdb"), str(rep / "traj.xtc"))
        el = elements(u)
        keep = [i for i, e in enumerate(el) if e != "H"]
        h_idx = [i for i in keep if i < N_HOST]
        g_idx = [i for i in keep if i >= N_HOST]
        if [el[i] for i in h_idx] != [sdf.GetAtomWithIdx(i).GetSymbol() for i in sdf_heavy]:
            raise ValueError(f"{gid}: host atom order differs from host-cb7.sdf")
        t, x = read_solute_frames(rep, N_HOST, len(el) - N_HOST)
        x = x * 10.0
        z = np.load(rep / "mmgbsa.npz")
        first = int(np.argmin(np.abs(t - z["time_ps"][0])))
        x = x[first : first + len(z["dE_kcal"])]
        frames = []
        for f in x[::STRIDE]:
            r, cm, ct = kabsch(f[h_idx], ref_host)
            g = (f - cm) @ r + ct
            frames.append({"h": ints(g[h_idx]), "g": ints(g[g_idx])})

        r, cm, ct = kabsch(sdf_xyz[sdf_heavy], ref_host)
        lines = (run_l1 / f"{gid}_pose.pdbqt").read_text().splitlines()
        atoms = [ln for ln in lines if ln.startswith("ATOM") and ln[77:79].strip() != "HD"]
        pose = np.array([[float(ln[30 + 8 * k : 38 + 8 * k]) for k in range(3)] for ln in atoms])
        pose = (pose - cm) @ r + ct
        kind = {"A": "C", "NA": "N", "OA": "O"}
        pose_el = [kind.get(ln[77:79].strip(), ln[77:79].strip()) for ln in atoms]
        dist = np.linalg.norm(pose[:, None] - pose[None], axis=2)
        pose_bonds = [[i, j] for i in range(len(pose)) for j in range(i + 1, len(pose))
                      if dist[i, j] < 1.75]  # fmt: skip

        if host is None:
            host = {
                "xyz": ints(ref_host),
                "el": [el[i] for i in h_idx],
                "bonds": bonds_of(u, h_idx, 0),
            }
        guests[gid] = {
            "el": [el[i] for i in g_idx],
            "bonds": bonds_of(u, h_idx + g_idx, len(h_idx)),
            "frames": frames,
            "time_ps": z["time_ps"].round(0).astype(int).tolist(),
            "dE": z["dE_kcal"].round(2).tolist(),
            "stride": STRIDE,
            "pose": ints(pose),
            "pose_el": pose_el,
            "pose_bonds": pose_bonds,
        }
    return {"host": host, "guests": guests}


def results() -> dict:
    df = pd.read_parquet(REPO_ROOT / "results/a.parquet")
    df = df[df.method.isin(METHODS.values())]
    names = {}
    for f in ("cb7_binding_dG.yml", "t4l_l99a_binding_dG.yml"):
        gt = yaml.safe_load((REPO_ROOT / "data/experimental" / f).read_text())
        for gid, g in gt.get("guests", gt.get("ligands", {})).items():
            names[gid] = g.get("name", gid.removeprefix("t4l_").replace("_", "-"))
    ligands = []
    for gid, sub in df.groupby("system", sort=False):
        row = {"id": gid, "name": names.get(gid, gid), "ref": float(sub.reference.iloc[0])}
        for short, m in METHODS.items():
            r = sub[sub.method == m]
            row[short] = round(float(r.prediction.mean()), 3)
            row[short + "_u"] = round(float(r.uncertainty.mean()), 3)
            row[short + "_s"] = float(r.wall_clock_s.sum())
        ligands.append(row)

    sc = score_a(df, n_boot=N_BOOT, seed=0)
    scores: dict = {}
    for series in SERIES:
        scores[series] = {}
        for short, m in METHODS.items():
            r = sc[(sc.series == series) & (sc.method == m)].iloc[0]
            keys = ("n", "spearman", "spearman_lo", "spearman_hi", "pairwise", "rmse")
            s = {k: round(float(r[k]), 3) for k in keys}
            sub = df[(df.method == m) & df.system.map(lambda x, se=series: in_series(x, se))]
            err = sub.prediction - sub.reference
            s["rmse_no_offset"] = round(float(err.std(ddof=0)), 3)
            s["offset"] = round(float(err.mean()), 3)
            s["median_s"] = round(float(sub.wall_clock_s.median()), 1)
            scores[series][short] = s
    delta = {
        s: {k: {a: round(float(b), 3) for a, b in delta_rho(df, s, METHODS[k]).items()}
            for k in ("L2", "L2ie")}
        for s in SERIES
    }  # fmt: skip
    return {"ligands": ligands, "scores": scores, "delta": delta}


def main() -> None:
    res = results()
    for series in SERIES:
        print(series)
        for k, s in res["scores"][series].items():
            print("   ", k, s)
        print("    delta", res["delta"][series])
    if TEMPLATE.exists():
        data = json.dumps(res | molecules(), separators=(",", ":"))
        OUT.write_text(TEMPLATE.read_text().replace("/*DATA*/null", data))
        print(OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
