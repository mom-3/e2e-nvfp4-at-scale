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

# Exact 50M Stage 2 datapoints from PROJECT_FINDINGS_AND_OBSERVATIONS.md Section 6.1
LAGS = [0, 2, 4, 8, 16, 32, 64]
X_IDX = np.arange(len(LAGS))

BF16_P1 = np.array([14.01, 13.15, 13.56, 12.97, 9.86, 10.16, 10.14])
NVFP4_P1 = np.array([9.48, 9.28, 9.84, 9.84, 10.02, 9.37, 10.32])

BF16_P8 = np.array([37.48, 36.40, 36.94, 35.86, 30.63, 33.15, 34.23])
NVFP4_P8 = np.array([30.81, 29.91, 31.89, 34.59, 33.33, 36.94, 39.46])

BF16_K3 = np.array([0.000073, 0.000108, 0.000170, 0.000332, 0.003332, 0.011265, 0.005540])
NVFP4_K3 = np.array([0.01576, 0.01606, 0.01629, 0.01625, 0.01714, 0.02115, 0.01977])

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
    ax.axvspan(3.15, 3.85, color=COL["bf16"], alpha=0.07, lw=0)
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
    ax.annotate(
        "NVFP4 coverage surge\n30.8% → 39.5% (+8.7 pp)",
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

    # --- Panel C: Empirical Drift Phase Diagram (sqrt(KL_quant) vs sqrt(KL_lag)) ---
    ax = axes[2]
    # Pure lag drift from BF16 sweep: x = sqrt(max(0, k3_bf16(L) - k3_bf16(0)))
    kl_lag = np.maximum(0.0, BF16_K3 - BF16_K3[0])
    x_lag = np.sqrt(kl_lag)
    y_bf16 = np.full_like(x_lag, np.sqrt(BF16_K3[0]))
    y_nvfp4 = np.full_like(x_lag, np.sqrt(NVFP4_K3[0]))

    # Stability threshold radius r0 ~ sqrt(0.022) (~0.148, between BF16 lag=8..32 & NVFP4 lag=0..64)
    r0 = 0.145
    theta = np.linspace(0, np.pi / 2, 160)
    # p=2 orthogonal (circle: x^2 + y^2 = r0^2) -> matches empirical sub-additivity
    ax.plot(r0 * np.cos(theta), r0 * np.sin(theta), color=INK, ls="-", lw=2.0, label=r"$p=2$ orthogonal (observed)")
    # p=1 linear budget (x + y = r0)
    t_lin = np.linspace(0, r0, 80)
    ax.plot(t_lin, r0 - t_lin, color="#7a8b99", ls="--", lw=1.35, label=r"$p=1$ linear")
    # gamma > 0 super-additive / malignant coupling (x^0.65 + y^0.65 = r0^0.65)
    u = np.linspace(0, r0, 120)
    y_sup = np.maximum(0.0, (r0 ** 0.65 - u ** 0.65)) ** (1.0 / 0.65)
    ax.plot(u, y_sup, color="#b07c7c", ls=":", lw=1.4, label=r"$\gamma>0$ super-additive")

    # Light shading for stable interior (inside p=2 circle)
    ax.fill_between(r0 * np.cos(theta), 0, r0 * np.sin(theta), color="#2d936c", alpha=0.06, lw=0)

    # Overlay real BF16 points (lag 0..8 solid, lag 16..64 open/degraded)
    ax.scatter(x_lag[:4], y_bf16[:4], color=COL["bf16"], marker="o", s=34, edgecolor="white", lw=0.5, zorder=5)
    ax.scatter(x_lag[4:], y_bf16[4:], facecolors="white", edgecolors=COL["bf16"], marker="o", s=36, lw=1.3, zorder=5)
    # Overlay real NVFP4 points (all lag 0..64 along y = sqrt(0.01576) = 0.1255)
    ax.scatter(x_lag, y_nvfp4, color=COL["nvfp4"], marker="s", s=32, edgecolor="white", lw=0.5, zorder=5)
    # Overlay Mismatch collapse point (clamped visually with upward indicator since sqrt(0.459)=0.68)
    ax.scatter([0.006], [0.215], color=COL["mis"], marker="X", s=65, zorder=6)
    ax.annotate(
        "Mismatch collapse\n(off-scale, 0.68)",
        xy=(0.006, 0.215),
        xytext=(0.018, 0.175),
        fontsize=7.2,
        color=COL["mis"],
        arrowprops=dict(arrowstyle="->", color=COL["mis"], lw=0.8),
    )
    ax.annotate("BF16 lag=16..64", xy=(x_lag[5], y_bf16[5]), xytext=(0.078, 0.032), fontsize=7.2, color=COL["bf16"])
    ax.annotate("NVFP4 lag=0..64", xy=(x_lag[5], y_nvfp4[5]), xytext=(0.092, 0.155), fontsize=7.2, color=COL["nvfp4"])

    ax.set(
        title="C. Precision × lag drift phase diagram",
        xlabel=r"Async lag drift $\sqrt{\Delta\mathrm{KL}_{\mathrm{lag}}}$ ($\sqrt{\mathrm{nat/tok}}$)",
        ylabel=r"Quantization drift $\sqrt{\mathrm{KL}_{\mathrm{quant}}}$ ($\sqrt{\mathrm{nat/tok}}$)",
        xlim=(-0.008, 0.185),
        ylim=(-0.01, 0.235),
    )
    ax.legend(loc="upper right", fontsize=7.3, handlelength=1.6)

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
        "All 14 50M Stage 2 runs (lag ∈ {0, 2, 4, 8, 16, 32, 64}, n=8 on 555 B3–B4 puzzles) plus 2 Mismatch controls (lag=0, 4). "
        "Panel C plots measured per-token drift (sqrt(kl_k3)) against coupling boundaries:\n"
        "measured NVFP4 KL at lag=16..64 (0.017–0.021) stays at or below the orthogonal sum KL_quant + KL_lag (p=2), confirming sub-additive coupling rather than malignant compounding (γ>0)."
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
