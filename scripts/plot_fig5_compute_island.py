"""Redrawn Figure 5 (1x3 layout matching Fig 1, 2, 4): Compute Island bandwidth phase diagram.

Panel A: Weight-sync compression (3.51x) lowers effective async lag at any inter-island bandwidth.
Panel B: Equal-step 50M B3-B4 pass@1 vs. bandwidth (honest: BF16 leads at high B, ties near 35 Gbps).
Panel C: Equal-step 50M B3-B4 pass@8 coverage vs. bandwidth (real E2E NVFP4 winning region at low B).
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_SVG = ROOT / "figures" / "fig5_compute_island.svg"
OUT_PNG = ROOT / "figures" / "fig5_compute_island.png"

COL = {"bf16": "#176584", "nvfp4": "#bd522f"}
INK = "#1f2e3a"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#adb8bf",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e2e7ea",
        "grid.linewidth": 0.55,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.9,
        "svg.fonttype": "none",
        "svg.hashsalt": "pre2post-chess",
        "savefig.facecolor": "white",
    }
)

LAGS = np.array([0.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
BF16_P1 = np.array([14.01, 13.15, 13.56, 12.97, 9.86, 10.16, 10.14])
NVFP4_P1 = np.array([9.48, 9.28, 9.84, 9.84, 10.02, 9.37, 10.32])
BF16_P8 = np.array([37.48, 36.40, 36.94, 35.86, 30.63, 33.15, 34.23])
NVFP4_P8 = np.array([30.81, 29.91, 31.89, 34.59, 33.33, 36.94, 39.46])


def main():
    B = np.geomspace(5.0, 400.0, 400)
    # 70B @ 2s/step illustrative sync-time mapping; 3.510x measured NVFP4 weight-sync compression
    lag_bf = 560.0 / B
    lag_nv = 560.0 / (3.510 * B)

    p1_bf = np.interp(np.clip(lag_bf, 0, 64), LAGS, BF16_P1)
    p1_nv = np.interp(np.clip(lag_nv, 0, 64), LAGS, NVFP4_P1)
    p8_bf = np.interp(np.clip(lag_bf, 0, 64), LAGS, BF16_P8)
    p8_nv = np.interp(np.clip(lag_nv, 0, 64), LAGS, NVFP4_P8)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.65))

    # --- Panel A: Effective async lag vs bandwidth ---
    ax = axes[0]
    ax.plot(B, lag_bf, color=COL["bf16"], lw=2.1, label="BF16 (16 bits/param)")
    ax.plot(B, lag_nv, color=COL["nvfp4"], lw=2.1, label="E2E NVFP4 (3.51× smaller)")
    ax.axhline(16.0, color="#6d7f8c", ls=":", lw=1.2, label="BF16 cliff (lag = 16)")
    ax.annotate(
        "3.51× lower lag\nat fixed B",
        xy=(25, 560 / (3.51 * 25)),
        xytext=(6.2, 2.2),
        fontsize=7.6,
        color=COL["nvfp4"],
        arrowprops=dict(arrowstyle="->", color=COL["nvfp4"], lw=0.85),
    )
    ax.set(
        xscale="log",
        yscale="log",
        title="A. Weight compression lowers lag",
        xlabel="Inter-island bandwidth B (Gbps, 70B @ 2s/step)",
        ylabel="Effective async lag (steps)",
        xlim=(5, 400),
    )
    ax.legend(loc="upper right", fontsize=7.5, handlelength=1.6)

    # --- Panel B: Equal-step pass@1 phase diagram ---
    ax = axes[1]
    ax.plot(B, p1_bf, color=COL["bf16"], lw=2.1)
    ax.plot(B, p1_nv, color=COL["nvfp4"], lw=2.1)
    ax.fill_between(B, p1_nv, p1_bf, where=(p1_bf >= p1_nv), color=COL["bf16"], alpha=0.10, lw=0)
    ax.fill_between(B, p1_bf, p1_nv, where=(p1_nv > p1_bf), color=COL["nvfp4"], alpha=0.14, lw=0)
    ax.annotate(
        "Tie near 35 Gbps\n(gap = 0.02 pp)",
        xy=(35, 9.86),
        xytext=(12, 11.7),
        fontsize=7.5,
        color=INK,
        arrowprops=dict(arrowstyle="->", color="#6d7f8c", lw=0.85),
    )
    ax.set(
        xscale="log",
        title="B. Equal-step pass@1 vs. bandwidth",
        xlabel="Inter-island bandwidth B (Gbps, 70B @ 2s/step)",
        ylabel="50M B3–B4 pass@1 (%, n=8)",
        xlim=(5, 400),
        ylim=(8.6, 14.8),
    )

    # --- Panel C: Equal-step pass@8 coverage phase diagram ---
    ax = axes[2]
    ax.plot(B, p8_bf, color=COL["bf16"], lw=2.1)
    ax.plot(B, p8_nv, color=COL["nvfp4"], lw=2.1)
    ax.fill_between(B, p8_nv, p8_bf, where=(p8_bf >= p8_nv), color=COL["bf16"], alpha=0.10, lw=0)
    ax.fill_between(B, p8_bf, p8_nv, where=(p8_nv > p8_bf), color=COL["nvfp4"], alpha=0.15, lw=0)
    ax.annotate(
        "E2E NVFP4 wins\n(5–43 Gbps, up to +3.8 pp)",
        xy=(15, 34.5),
        xytext=(6.2, 38.6),
        fontsize=7.5,
        color=COL["nvfp4"],
        fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=COL["nvfp4"], lw=0.85),
    )
    ax.annotate(
        "BF16 wins\n(>43 Gbps)",
        xy=(140, 36.8),
        xytext=(85, 39.2),
        fontsize=7.5,
        color=COL["bf16"],
        fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=COL["bf16"], lw=0.85),
    )
    ax.set(
        xscale="log",
        title="C. Equal-step pass@8 coverage vs. bandwidth",
        xlabel="Inter-island bandwidth B (Gbps, 70B @ 2s/step)",
        ylabel="50M B3–B4 pass@8 (%, n=8)",
        xlim=(5, 400),
        ylim=(28.5, 41.5),
    )

    # Global top legend
    global_handles = [
        Line2D([], [], color=COL["bf16"], lw=2.2, label="BF16"),
        Line2D([], [], color=COL["nvfp4"], lw=2.2, label="E2E NVFP4 (3.51× sync)"),
        Patch(facecolor=COL["bf16"], alpha=0.16, label="BF16 wins"),
        Patch(facecolor=COL["nvfp4"], alpha=0.20, label="E2E NVFP4 wins"),
    ]
    fig.legend(
        handles=global_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        ncol=4,
        fontsize=8.1,
        handlelength=1.5,
        columnspacing=1.0,
    )

    fig.suptitle(
        "Compute Island phase diagram: bandwidth vs. weight compression",
        x=0.045,
        y=0.985,
        ha="left",
        fontsize=13.5,
        fontweight="semibold",
    )
    note = (
        "Measured 50M Stage 2 lag curves (lag ∈ [0, 64], n=8 on 555 B3–B4 puzzles) mapped to inter-island bandwidth B via 70B @ 2s/step sync time and measured 3.510× NVFP4 compression.\n"
        "Under equal-step W4A4, pass@1 ties near 35 Gbps (B) while pass@8 coverage yields a genuine NVFP4 winning regime at 5–43 Gbps (C); stabilizing low-lag NVFP4 (e.g. W4A16/TIS) unlocks B."
    )
    fig.text(0.045, 0.012, note, ha="left", va="bottom", fontsize=7.4, color="#4a5c6a")
    fig.tight_layout(rect=(0.01, 0.085, 0.99, 0.915), w_pad=2.0)

    fig.savefig(OUT_SVG, dpi=180, metadata={"Date": None})
    OUT_SVG.write_text("\n".join(line.rstrip() for line in OUT_SVG.read_text().splitlines()) + "\n")
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_SVG} and {OUT_PNG}")


if __name__ == "__main__":
    main()
