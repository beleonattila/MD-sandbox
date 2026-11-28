"""Build the explainer page for branch A question 2: is the L2 -> L3 step worth it?

Reads results/a.parquet, the L3 ABFE leg outputs (u_kln.npz, leg_result.json) and the L2
amantadine trajectory in runs/a (disposable: the page cannot be rebuilt after
``make clean-runs``). Nothing is simulated and no result is written.

    PYTHONPATH=src micromamba run -n mdbench-md python scripts/q2_page.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # as engines/abfe.py: keep pymbar off the GPU

import numpy as np
import q1_page as q1
from pymbar import MBAR

from mdbench import REPO_ROOT

GUEST = "cb7_s1_g23"
KT_KCAL = 0.0019872043 * 298.15  # temperature_K in the L3 config
RUNS = {"dense": "ce71233791aa", "pilot": "515dab492b02"}
TEMPLATE = Path(__file__).with_name("q2_page.template.html")
OUT = REPO_ROOT / "reports" / "a_q2_l2_vs_l3.html"


def profile(u_kln: np.ndarray, n_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MBAR free energy of every state relative to state 0, with its sd (kT)."""
    k = u_kln.shape[0]
    u_kn = np.concatenate([u_kln[i, :, : n_k[i]] for i in range(k)], axis=1)
    r = MBAR(u_kn, n_k, solver_protocol="robust").compute_free_energy_differences()
    return r["Delta_f"][0], r["dDelta_f"][0]


def leg(run: str, name: str) -> dict:
    d = next((REPO_ROOT / "runs/a/cb7").glob(f"L3-abfe_hrex_mbar-r0-{run}")) / GUEST / name
    r = json.loads((d / "leg_result.json").read_text())
    z = np.load(d / "u_kln.npz")
    f, df = profile(z["u_kln"], z["n_k"])
    if abs(f[-1] - r["dF_kT_own_mbar"]) > 0.05:
        raise ValueError(f"{d}: MBAR profile end {f[-1]:.2f} != recorded {r['dF_kT_own_mbar']:.2f}")
    sched = r["info"]["schedule"]
    n = r["info"]["n_states"]
    return {
        "restraint": sched.get("lambda_restraints", [0.0] * n),
        "elec": sched["lambda_electrostatics"],
        "lj": sched["lambda_sterics"],
        "f": np.round(f, 2).tolist(),
        "f_sd": np.round(df, 2).tolist(),
        "overlap": np.round(r["neighbour_overlap"], 4).tolist(),
        "forward": r["dF_kT_forward"],
        "halves": [r["dF_kT_first_half"], r["dF_kT_second_half"]],
        "dF": r["dF_kT"],
        "round_trips": r["round_trips"],
        "n_states": n,
        "wall_s": r["wall_clock_s"],
        "ns": r.get("simulated_ns_total"),
    }


def abfe(run: str) -> dict:
    root = next((REPO_ROOT / "runs/a/cb7").glob(f"L3-abfe_hrex_mbar-r0-{run}")) / GUEST
    res = json.loads((root / "abfe_result.json").read_text())["result"]
    legs = {name: leg(run, name) for name in ("complex", "solvent")}
    ss = res["standard_state_kT"]
    # Binding dG from the same fraction of each leg's data (the forward estimates).
    fwd = [
        [fc, round((fs - cc + ss) * KT_KCAL, 3)]
        for (fc, cc), (_, fs) in zip(
            legs["complex"]["forward"], legs["solvent"]["forward"], strict=True
        )
    ]
    check = (legs["solvent"]["dF"] - legs["complex"]["dF"] + ss) * KT_KCAL
    if abs(check - res["dG_kcal"]) > 1e-6:
        raise ValueError(f"{run}: cycle sum {check} != recorded {res['dG_kcal']}")
    return {
        "legs": legs,
        "standard_state_kT": ss,
        "dG": res["dG_kcal"],
        "sigma": res["sigma_kcal"],
        "wall_s": res["wall_clock_s"],
        "forward_dG": fwd,
    }


def main() -> None:
    q1.SHOWN = [GUEST]
    data = q1.results() | q1.molecules()
    data["abfe"] = {k: abfe(v) for k, v in RUNS.items()}
    data["kT_kcal"] = KT_KCAL
    for k, a in data["abfe"].items():
        print(k, round(a["dG"], 3), "+-", round(a["sigma"], 3), "forward", a["forward_dG"])
        for name, lg in a["legs"].items():
            print("   ", name, lg["n_states"], "states, dF", round(lg["dF"], 2),
                  "min overlap", min(lg["overlap"]), "trips", lg["round_trips"])  # fmt: skip
    OUT.write_text(
        TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    )
    print(OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
