"""Plot Fig. 5 for the audited 50M GB300 scenario, using the completed reward curves."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/stage2_lag"))
import gb300_roofline as roof

# One GB300 GPU on each island, native F4+B16, peak utilization, no extra latency.
SCENARIO = [
    "--params",
    "47288832",
    "--bf16-params",
    "47245312",
    "--unpacked",
    "102912",
    "--bf16-unpacked",
    "59392",
    "--outer-scales",
    "84",
    "--residual-bits",
    "32",
    "--batch",
    "128",
    "--train-tokens",
    "79090",
    "--decode-tokens",
    "53521",
    "--extra-forward-tokens",
    "79090",
    "--prefill-tokens",
    "25000",
]
LAGS = {0, 2, 4, 8, 16, 32, 64}


def build_grid(path):
    costs = json.loads(
        subprocess.check_output([sys.executable, roof.__file__, *SCENARIO])
    )
    coeff = costs["minimum_gbps_to_deliver_every_update"]
    hours = {
        p: times["step_seconds"] * 2 / 3600 for p, times in costs["pipeline"].items()
    }
    terminal = roof.at_budget(path, "50m", {p: 600 for p in hours})
    if any(curve.keys() != LAGS for curve in terminal.values()):
        raise ValueError(
            "Figure requires the complete matched 50M lag sweep and both lag-zero anchors"
        )
    # Exact iso-budget edges wherever either arm completes an update. Start once
    # both arms have reached the first positive scheduled evaluation at step 50.
    low, high = 50 * max(hours.values()), 600 * min(hours.values())
    edges = np.unique(np.concatenate([np.arange(601) * h for h in hours.values()]))
    budgets = np.r_[low, edges[(low < edges) & (edges < high)], high]
    bandwidth = np.geomspace(0.1, 32.0, 501)
    # Include every discrete transport boundary exactly, including support cutoffs.
    changes = [r["low_gbps"] for r in roof.latest_only(terminal, coeff)["intervals"]]
    minimum_bandwidth = roof.crossings(terminal, coeff)["supported_gbps"][0]
    changes.append(minimum_bandwidth)
    bandwidth = np.unique(
        np.r_[bandwidth, [v for v in changes if bandwidth[0] < v < bandwidth[-1]]]
    )
    mid = np.sqrt(bandwidth[:-1] * bandwidth[1:])
    supported = mid >= minimum_bandwidth
    grid = np.full((2, len(budgets) - 1, len(mid)), np.nan)
    for i, hours_mid in enumerate((budgets[1:] + budgets[:-1]) / 2):
        curves = roof.at_budget(
            path, "50m", {p: int(hours_mid / h) for p, h in hours.items()}
        )
        rewards = {}
        for p, curve in curves.items():
            lags = sorted(curve)
            rewards[p] = np.interp(
                coeff[p] / mid[supported], lags, [curve[k] for k in lags]
            )
        grid[0, i, supported] = 100 * (rewards["nvfp4"] - rewards["bf16"])
        for interval in roof.latest_only(curves, coeff)["intervals"]:
            select = (mid >= interval["low_gbps"]) & (
                mid < (interval["high_gbps"] or np.inf)
            )
            rewards = interval["projected_rewards"]
            grid[1, i, select] = 100 * (rewards["nvfp4"] - rewards["bf16"])
    return bandwidth, budgets, grid, costs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--curves", type=Path, default=ROOT / "results/audit3/curves.csv")
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "figures/audit3/gb300_bandwidth_budget.png",
    )
    args = ap.parse_args()
    bandwidth, budgets, grid, costs = build_grid(args.curves)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.087, right=0.882, top=0.78, bottom=0.24, wspace=0.09)
    fig.suptitle(
        "Where does NVFP4 improve projected puzzle reward?",
        x=0.086,
        y=0.972,
        ha="left",
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.087,
        0.892,
        "50M models on two GB300 islands  ·  F4+B16 learner  ·  equal post-SFT GPU-hours",
        fontsize=11,
        color="#38464b",
    )
    cmap = LinearSegmentedColormap.from_list(
        "reward", ["#aa4318", "#e3a579", "#faf8f2", "#78b4b4", "#11676e"]
    )
    vmax = max(1, int(np.ceil(np.nanmax(np.abs(grid)))))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    for ax, values, title in zip(
        axes, grid, ["Fixed transfer delay", "Latest-only publication"]
    ):
        ax.set_facecolor("#d7dce0")
        mesh = ax.pcolormesh(
            bandwidth,
            budgets,
            np.ma.masked_invalid(values),
            cmap=cmap,
            norm=norm,
            shading="flat",
            rasterized=True,
        )
        ax.set_xscale("log")
        ax.set_xticks(
            [0.1, 0.3, 1, 3, 10, 30], labels=["0.1", "0.3", "1", "3", "10", "30"]
        )
        ax.set_ylim(budgets[0], budgets[-1])
        ax.set_title(title, loc="left", fontsize=13, pad=10)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.set_xlabel("Achieved bandwidth (Gbit/s)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("RL GPU-hours per arm")
    cax = fig.add_axes([0.906, 0.24, 0.016, 0.54])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("NVFP4 − BF16 pass@1 (percentage points)")
    fig.text(
        0.087,
        0.108,
        "Orange favors BF16. Teal favors NVFP4. Gray is outside the measured lag range.",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.087,
        0.053,
        "Rewards interpolate one 554-puzzle learning curve per arm and lag. "
        "Step times and link behavior are modeled.",
        fontsize=9.5,
        color="#38464b",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(args.curves.read_bytes()).hexdigest()
    fig.savefig(
        args.output,
        dpi=200,
        metadata={
            "Description": json.dumps(
                {
                    "curves_sha256": digest,
                    "roofline_args": SCENARIO,
                    "pipeline": costs["pipeline"],
                    "minimum_gbps_to_deliver_every_update": costs[
                        "minimum_gbps_to_deliver_every_update"
                    ],
                }
            )
        },
    )
    plt.close(fig)
    print(
        f"{args.output}: curve SHA-256 {digest}, modeled budget {budgets[0]:.6f}–{budgets[-1]:.6f} GPU-hours"
    )


if __name__ == "__main__":
    main()
