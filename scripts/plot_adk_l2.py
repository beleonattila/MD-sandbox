"""Figure for an AdK L2 unbiased MD run: domain angles over time and in the angle plane.

    python scripts/plot_adk_l2.py reports/c_adk_L2_unbiased_md_r0 \
        -o reports/c_adk_L2_unbiased_md_r0.png

Reads ``cv_timeseries.csv`` and ``config.resolved.yml`` from the run (or archive) directory.
The crystal endpoint angles come from the L1 ``static_cv_crystal`` rows in
``results/c.parquet``; the closed box and discarded equilibration come from the config.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def endpoints(results: Path) -> dict[str, tuple[float, float]]:
    """(theta_nmp, theta_lid) in degrees for the open and closed crystal structures."""
    d = pd.read_parquet(results)
    d = d[(d.level == "L1") & (d.method == "static_cv_crystal")].set_index("system")
    return {
        s: (float(d.at[f"adk_{s}_theta_nmp", "prediction"]),
            float(d.at[f"adk_{s}_theta_lid", "prediction"]))
        for s in ("open", "closed")
    }  # fmt: skip


def plot(run_dir: Path, out: Path, results: Path) -> Path:
    cfg = yaml.safe_load((run_dir / "config.resolved.yml").read_text())
    ts = np.genfromtxt(run_dir / "cv_timeseries.csv", delimiter=",", names=True)
    t_ns = ts["time_ps"] / 1000.0
    nmp, lid = ts["theta_nmp_deg"], ts["theta_lid_deg"]
    box = cfg["analysis"]["closed"]
    discard_ns = float(cfg["analysis"].get("discard_ps", 0.0)) / 1000.0
    ends = endpoints(results)
    keep = t_ns >= discard_ns

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for a, y, key, label in ((ax[0], nmp, 0, "θ_NMP"), (ax[1], lid, 1, "θ_LID")):
        a.plot(t_ns, y, color="#3b6ea8", lw=0.8)
        a.axhline(ends["open"][key], color="#2a9d5c", ls="--", lw=1, label="4AKE open")
        a.axhline(ends["closed"][key], color="#c0504d", ls="--", lw=1, label="1AKE closed")
        thr = box["theta_nmp_max"] if key == 0 else box["theta_lid_max"]
        a.axhline(thr, color="0.5", ls=":", lw=1, label="closed-box edge")
        a.axvspan(0, discard_ns, color="0.85", label="discarded")
        a.set(xlabel="simulated time (ns)", ylabel=f"{label} (deg)", xlim=(0, t_ns[-1]))
        a.set_title(f"{label} over time")
        a.legend(fontsize=7, loc="lower right")

    ax[2].scatter(nmp[keep], lid[keep], s=4, c=t_ns[keep], cmap="viridis", alpha=0.7)
    ax[2].add_patch(plt.Rectangle((0, 0), box["theta_nmp_max"], box["theta_lid_max"],
                                  fc="#c0504d", alpha=0.08, ec="#c0504d", ls=":"))  # fmt: skip
    for s, c in (("open", "#2a9d5c"), ("closed", "#c0504d")):
        ax[2].plot(*ends[s], marker="*", ms=14, color=c, mec="k", label=f"{s} crystal")
    ax[2].set(xlabel="θ_NMP (deg)", ylabel="θ_LID (deg)", xlim=(35, 85), ylim=(95, 165))
    ax[2].set_title("Angle plane (colour = time; shaded = closed box)")
    ax[2].legend(fontsize=7, loc="lower right")

    total_ns = float(cfg["md"]["n_steps"]) * float(cfg["md"]["timestep_fs"]) * 1e-6
    closed = (nmp[keep] < box["theta_nmp_max"]) & (lid[keep] < box["theta_lid_max"])
    p_closed = float(np.mean(closed))
    fig.suptitle(
        f"AdK L2: unbiased MD, replicate {cfg.get('replicate', 0)}, {total_ns:.0f} ns "
        f"(amber14/TIP3P, 300 K); p_closed = {p_closed:.2f} after {discard_ns:.0f} ns discarded"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "c.parquet")
    a = ap.parse_args()
    print(plot(a.run_dir, a.out, a.results))


if __name__ == "__main__":
    main()
