"""Redrawn Figure 4 (1x3 layout matching Fig 1 & Fig 2): Async policy lag & precision-lag phase diagram.

Panel A: 50M B3-B4 pass@1 (%) vs. async lag (0..64) + Group C Mismatch collapse.
Panel B: 50M B3-B4 pass@8 (%) coverage vs. async lag (0..64), showing high-lag coverage surge.
Panel C: Empirical Drift Phase Diagram (sqrt(KL_quant) vs. sqrt(KL_lag)) with p=2 (orthogonal),
         p=1 (linear), and gamma>0 (super-additive) boundaries + measured points overlaid.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_SVG = ROOT / "figures" / "fig4_async_lag.svg"
OUT_PNG = ROOT / "figures" / "fig4_async_lag.png"

COL = {"bf16": "#176584", "nvfp4": "#bd522f", "mis": "#5c6670"}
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
        "lines.linewidth": 1.85,
        "svg.fonttype": "none",
        "svg.hashsalt": "pre2post-chess",
        "savefig.facecolor": "white",
    }
)

# Exact 50M Stage 2 datapoints from docs/research/PROJECT_FINDINGS_AND_OBSERVATIONS.md Section 6.1
LAGS = [0, 2, 4, 8, 16, 32, 64]
X_IDX = np.arange(len(LAGS))

BF16_P1 = np.array([14.01, 13.15, 13.56, 12.97, 9.86, 10.16, 10.14])
NVFP4_P1 = np.array([9.48, 9.28, 9.84, 9.84, 10.02, 9.37, 10.32])

BF16_P8 = np.array([37.48, 36.40, 36.94, 35.86, 30.63, 33.15, 34.23])
NVFP4_P8 = np.array([30.81, 29.91, 31.89, 34.59, 33.33, 36.94, 39.46])

# Post-warmup (steps 65..200) mean kl_k3 from results/audit3/stage2.json (lag=0 from Stage 1)
BF16_K3 = np.array([0.000073, 0.0001055, 0.0001670, 0.0003392, 0.0028829, 0.0033628, 0.0023376])
NVFP4_K3 = np.array([0.01576, 0.017138, 0.017663, 0.017750, 0.018437, 0.019941, 0.020437])

MIS_LAGS_IDX = np.array([0, 2])  # lag=0, lag=4
MIS_P1 = np.array([0.11, 0.05])
MIS_P8 = np.array([0.72, 0.36])
MIS_K3 = np.array([0.459, 0.383])


def main():
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.65))

    # --- Panel A: 50M B3-B4 pass@1 vs async lag ---
    ax = axes[0]
    ax.plot(X_IDX, BF16_P1, color=COL["bf16"], marker="o", ms=5.5, mec="white", mew=0.6, lw=2.1, label="50M BF16")
    ax.plot(X_IDX, NVFP4_P1, color=COL["nvfp4"], marker="s", ms=5.5, mec="white", mew=0.6, lw=2.1, label="50M E2E NVFP4")
    ax.plot(
        MIS_LAGS_IDX,
        MIS_P1,
        color=COL["mis"],
        ls="--",
        marker="x",
        ms=6.5,
        mew=1.6,
        lw=1.5,
        label="Mismatch (BF16+NVFP4)",
    )
    ax.axhline(7.70, color=COL["bf16"], ls=":", lw=1.1, alpha=0.75)
    ax.axhline(8.38, color=COL["nvfp4"], ls=":", lw=1.1, alpha=0.75)
    ax.text(0.05, 7.15, "BF16 SFT (7.7%)", fontsize=7.0, color=COL["bf16"], va="top")
    ax.text(0.05, 8.65, "NVFP4 SFT (8.4%)", fontsize=7.0, color=COL["nvfp4"], va="bottom")
    ax.annotate(
        "BF16 cliff\n(−3.1 pp)",
        xy=(3.5, 11.4),
        xytext=(4.15, 13.3),
        fontsize=7.6,
        color=COL["bf16"],
        fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=COL["bf16"], lw=0.85),
    )
    ax.annotate(
        "Sub-additive:\n−4.7 pp interaction",
        xy=(6, 10.32),
        xytext=(3.65, 6.2),
        fontsize=7.6,
        color=COL["nvfp4"],
        arrowprops=dict(arrowstyle="->", color=COL["nvfp4"], lw=0.85),
    )
    ax.set(
        title="A. 50M B3–B4 pass@1 vs. async lag",
        xlabel="Async policy lag (steps)",
        ylabel="B3–B4 pass@1 (%, n=8)",
        ylim=(-0.7, 16.0),
    )
    ax.set_xticks(X_IDX)
    ax.set_xticklabels([str(l) for l in LAGS])

    # --- Panel B: 50M B3-B4 pass@8 coverage vs async lag ---
    ax = axes[1]
    ax.plot(X_IDX, BF16_P8, color=COL["bf16"], marker="o", ms=5.5, mec="white", mew=0.6, lw=2.1)
    ax.plot(X_IDX, NVFP4_P8, color=COL["nvfp4"], marker="s", ms=5.5, mec="white", mew=0.6, lw=2.1)
    ax.axhline(30.45, color=COL["bf16"], ls=":", lw=1.1, alpha=0.75)
    ax.axhline(34.41, color=COL["nvfp4"], ls=":", lw=1.1, alpha=0.75)
    ax.text(0.05, 29.8, "BF16 SFT (30.5%)", fontsize=7.0, color=COL["bf16"], va="top")
    ax.text(0.05, 34.75, "NVFP4 SFT (34.4%)", fontsize=7.0, color=COL["nvfp4"], va="bottom")
    ax.annotate(
        "NVFP4 coverage surge\n30.8% → 39.5% (+5.1 pp over SFT)",
        xy=(6, 39.46),
        xytext=(1.7, 40.2),
        fontsize=7.6,
        color=COL["nvfp4"],
        fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=COL["nvfp4"], lw=0.85),
    )
    ax.annotate(
        "BF16: 34.2%\nat lag=64",
        xy=(6, 34.23),
        xytext=(4.2, 27.6),
        fontsize=7.5,
        color=COL["bf16"],
        arrowprops=dict(arrowstyle="->", color=COL["bf16"], lw=0.8),
    )
    ax.set(
        title="B. 50M B3–B4 pass@8 coverage",
        xlabel="Async policy lag (steps)",
        ylabel="B3–B4 pass@8 (%, n=8)",
        ylim=(25.5, 43.8),
    )
    ax.set_xticks(X_IDX)
    ax.set_xticklabels([str(l) for l in LAGS])

    # --- Panel C: Empirical KL Additivity Test (same X-axis: Async policy lag 0..64) ---
    ax = axes[2]
    kl_quant = NVFP4_K3[0]
    kl_lag = np.maximum(0.0, BF16_K3 - BF16_K3[0])
    pred_p2 = kl_quant + kl_lag
    pred_p1 = (np.sqrt(kl_quant) + np.sqrt(kl_lag)) ** 2

    ax.plot(X_IDX, pred_p1, color="#7a8b99", ls="--", lw=1.6, label=r"$p=1$ collinear $(\sqrt{\mathrm{KL}_q}+\sqrt{\Delta\mathrm{KL}_{\mathrm{lag}}})^2$")
    ax.plot(X_IDX, pred_p2, color=INK, ls="-.", lw=1.65, label=r"$p=2$ orthogonal $\mathrm{KL}_q+\Delta\mathrm{KL}_{\mathrm{lag}}$")
    ax.fill_between(X_IDX, NVFP4_K3, pred_p1, color="#7a8b99", alpha=0.07, lw=0)
    ax.plot(X_IDX, NVFP4_K3, color=COL["nvfp4"], marker="s", ms=5.5, mec="white", mew=0.6, lw=2.1, zorder=5)
    ax.plot(X_IDX, BF16_K3, color=COL["bf16"], marker="o", ms=5.5, mec="white", mew=0.6, lw=2.1, zorder=5)

    ax.annotate(
        "Matches $p=2$\n(1.7× below $p=1$)",
        xy=(5, NVFP4_K3[5]),
        xytext=(2.6, 0.0255),
        fontsize=7.5,
        color=COL["nvfp4"],
        fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=COL["nvfp4"], lw=0.85),
    )

    ax.set(
        title="C. Post-warmup KL drift (steps 65–200)",
        xlabel="Async policy lag (steps)",
        ylabel=r"Post-warmup $\mathrm{kl}_{k3}$ (nat/tok)",
        ylim=(-0.0015, 0.040),
    )
    ax.set_xticks(X_IDX)
    ax.set_xticklabels([str(l) for l in LAGS])
    ax.legend(loc="upper left", fontsize=7.2, handlelength=1.8)

    # Global top legend
    global_handles = [
        Line2D([], [], color=COL["bf16"], marker="o", ms=5.5, lw=2.0, label="50M BF16"),
        Line2D([], [], color=COL["nvfp4"], marker="s", ms=5.5, lw=2.0, label="50M E2E NVFP4"),
        Line2D([], [], color=COL["mis"], marker="x", ms=6.0, ls="--", lw=1.5, label="Mismatch (BF16+NVFP4)"),
    ]
    fig.legend(
        handles=global_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        ncol=3,
        fontsize=8.2,
        handlelength=1.6,
        columnspacing=1.1,
    )

    fig.suptitle(
        "Asynchronous policy lag and precision–lag interaction (50M @ 9.2B)",
        x=0.045,
        y=0.985,
        ha="left",
        fontsize=13.5,
        fontweight="semibold",
    )
    note = (
        "All 14 50M Stage 2 runs (lag ∈ {0, 2, 4, 8, 16, 32, 64}, n=8 on 555 B3–B4 puzzles) plus 2 Mismatch controls (lag=0, 4); dotted lines in A–B show SFT step-0 baselines.\n"
        "Panel C compares post-warmup kl_k3 (steps 65–200, lag=0 from Stage 1) vs. zero-free-parameter predictions from KL_q=NVFP4(0) and ΔKL_lag=BF16(L)−BF16(0)."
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
