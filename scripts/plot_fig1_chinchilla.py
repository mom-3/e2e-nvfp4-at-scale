"""Redrawn Figure 1: Pretraining Chinchilla scaling on clean common holdout (shards 45997 + 45998).

Uses the pooled shared-exponent fit with fixed floor E = 0.412 (N_eff / N = 0.7790)
from results/audit3/common_fit_45997_45998.json.
"""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results" / "audit3" / "common_fit_45997_45998.json"
OUT_SVG = ROOT / "figures" / "fig1_chinchilla.svg"
OUT_PNG = ROOT / "figures" / "fig1_chinchilla.png"

COL = {"bf16": "#176584", "nvfp4": "#bd522f"}
SC = {"5m": "#718397", "10m": "#2a7891", "20m": "#8b5fa0", "50m": "#c27d22"}
MARK = {"5m": "D", "10m": "o", "20m": "s", "50m": "^"}
SIZES = ("5m", "10m", "20m", "50m")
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
        "lines.linewidth": 1.75,
        "svg.fonttype": "none",
        "svg.hashsalt": "pre2post-chess",
        "savefig.facecolor": "white",
    }
)


def size_of(n):
    if n < 8e6:
        return "5m"
    if n < 15e6:
        return "10m"
    if n < 35e6:
        return "20m"
    return "50m"


def chin_loss(fit, N, T, k=1.0):
    return (
        fit["E"]
        + fit["a"] * (k * N / 1e7) ** (-fit["alpha"])
        + fit["b"] * (T / 1e9) ** (-fit["beta"])
    )


def chin_opt_N(fit, C, k=1.0):
    """Analytical Chinchilla optimum N*(C) minimizing L(k*N, C/(6N))."""
    a, b, alpha, beta = fit["a"], fit["b"], fit["alpha"], fit["beta"]
    # d/dN [ a*(k*N/1e7)^(-alpha) + b*(C/(6*N*1e9))^(-beta) ] = 0
    # => alpha * a * (k/1e7)^(-alpha) * N^(-alpha-1) = beta * b * (C/(6e9))^(-beta) * N^(beta-1)
    # => N^(alpha + beta) = (alpha * a / (beta * b)) * (k/1e7)^(-alpha) * (C / 6e9)^beta
    num = (alpha * a / (beta * b)) * ((k / 1e7) ** (-alpha)) * ((C / 6e9) ** beta)
    return num ** (1.0 / (alpha + beta))


def main():
    raw = json.loads(DATA_PATH.read_text())
    ckpts = raw["checkpoints"]
    for r in ckpts:
        r["size"] = size_of(r["N"])
    fit = raw["pooled_fixed_floor"]
    k4 = fit["N_eff_over_N"]

    bf16 = [r for r in ckpts if r["precision"] == "bf16"]
    nvfp4 = [r for r in ckpts if r["precision"] == "nvfp4"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.55))

    # --- Panel A: Checkpoint losses & pooled fit on shared X-axis ---
    ax = axes[0]
    t_grid_all = np.geomspace(2e8, 5.5e10, 200)
    for sz in SIZES:
        b_rows = sorted([r for r in bf16 if r["size"] == sz], key=lambda r: r["T"])
        n_rows = sorted([r for r in nvfp4 if r["size"] == sz], key=lambda r: r["T"])
        if b_rows:
            tb = np.array([r["T"] for r in b_rows])
            lb = np.array([r["L_pt"] for r in b_rows])
            nb = b_rows[0]["N"]
            tline = np.geomspace(tb.min(), tb.max(), 100)
            ax.plot(tline / 1e9, chin_loss(fit, nb, tline, k=1.0), color=SC[sz], lw=1.55, ls="-", zorder=2)
            ax.scatter(
                tb / 1e9, lb, color=SC[sz], marker=MARK[sz], s=26, edgecolor="white", linewidth=0.45, zorder=4
            )
        if n_rows:
            tn = np.array([r["T"] for r in n_rows])
            ln = np.array([r["L_pt"] for r in n_rows])
            nn = n_rows[0]["N"]
            tline = np.geomspace(tn.min(), tn.max(), 100)
            ax.plot(tline / 1e9, chin_loss(fit, nn, tline, k=k4), color=SC[sz], lw=1.55, ls="--", zorder=2)
            ax.scatter(
                tn / 1e9,
                ln,
                facecolors="white",
                edgecolors=SC[sz],
                marker=MARK[sz],
                s=28,
                linewidth=1.15,
                zorder=5,
            )

    ax.set(
        xscale="log",
        xlim=(0.18, 60),
        ylim=(0.46, 0.87),
        xlabel="Pretraining tokens (billions)",
        ylabel="Holdout NLL (nats, shards 45997+45998)",
        title="A. Checkpoint losses & pooled fit",
    )
    size_handles = [
        Line2D([], [], color=SC[sz], marker=MARK[sz], lw=1.5, ms=5.5, label=sz.upper()) for sz in SIZES
    ]
    prec_handles = [
        Line2D([], [], color=INK, ls="-", marker="o", ms=5, mfc=INK, mec="white", lw=1.5, label="BF16 (filled)"),
        Line2D(
            [], [], color=INK, ls="--", marker="o", ms=5, mfc="white", mec=INK, lw=1.5, label="NVFP4 (open)"
        ),
    ]
    leg1 = ax.legend(handles=size_handles, loc="upper right", ncol=2, handlelength=1.4, columnspacing=0.8)
    ax.add_artist(leg1)
    ax.legend(handles=prec_handles, loc="lower left", handlelength=1.8)

    # --- Panel B: IsoFLOP sections (BF16 vs NVFP4 under pooled fit) ---
    ax = axes[1]
    n_grid = np.geomspace(4.5e6, 6.0e7, 250)
    # Actual IsoFLOP budgets designed into the sweep (with matched checkpoints on each slice)
    budgets = [6.50e16, 3.25e17, 1.30e18]
    b_colors = ["#3b2c6e", "#1f7a8c", "#2d936c"]
    b_labels = [r"$6.5\times 10^{16}$", r"$3.25\times 10^{17}$", r"$1.3\times 10^{18}$"]

    # Smooth optimal-N*(C) locus connecting the stars
    c_locus = np.geomspace(budgets[0], budgets[-1], 120)
    n_loc_bf = chin_opt_N(fit, c_locus, k=1.0)
    ok_bf = (n_loc_bf >= n_grid.min()) & (n_loc_bf <= n_grid.max())
    ax.plot(
        n_loc_bf[ok_bf] / 1e6,
        chin_loss(fit, n_loc_bf[ok_bf], c_locus[ok_bf] / (6.0 * n_loc_bf[ok_bf]), k=1.0),
        color=INK,
        ls="-",
        lw=1.35,
        alpha=0.75,
        zorder=5,
    )
    n_loc_nv = chin_opt_N(fit, c_locus, k=k4)
    ok_nv = (n_loc_nv >= n_grid.min()) & (n_loc_nv <= n_grid.max())
    ax.plot(
        n_loc_nv[ok_nv] / 1e6,
        chin_loss(fit, n_loc_nv[ok_nv], c_locus[ok_nv] / (6.0 * n_loc_nv[ok_nv]), k=k4),
        color=INK,
        ls="--",
        lw=1.25,
        alpha=0.65,
        zorder=5,
    )

    for c, col, lab in zip(budgets, b_colors, b_labels):
        t_grid = c / (6.0 * n_grid)
        # Only plot checkpoints actually belonging to this IsoFLOP slice (within +-16%)
        bf_slice = [r for r in bf16 if abs(6.0 * r["N"] * r["T"] - c) / c <= 0.16]
        nv_slice = [r for r in nvfp4 if abs(6.0 * r["N"] * r["T"] - c) / c <= 0.16]
        if bf_slice:
            ax.scatter(
                [r["N"] / 1e6 for r in bf_slice],
                [r["L_pt"] for r in bf_slice],
                color=col,
                marker="o",
                s=26,
                edgecolor="white",
                linewidth=0.5,
                zorder=5,
            )
        if nv_slice:
            ax.scatter(
                [r["N"] / 1e6 for r in nv_slice],
                [r["L_pt"] for r in nv_slice],
                facecolors="white",
                edgecolors=col,
                marker="o",
                s=28,
                linewidth=1.15,
                zorder=5,
            )
        # BF16 solid
        l_bf = chin_loss(fit, n_grid, t_grid, k=1.0)
        ax.plot(n_grid / 1e6, l_bf, color=col, ls="-", lw=1.7, label=f"{lab} FLOPs", zorder=4)
        n_opt_bf = chin_opt_N(fit, c, k=1.0)
        if n_grid.min() <= n_opt_bf <= n_grid.max():
            ax.plot(
                n_opt_bf / 1e6,
                chin_loss(fit, n_opt_bf, c / (6.0 * n_opt_bf), k=1.0),
                "*",
                color=col,
                mec=INK,
                mew=0.6,
                ms=10,
                zorder=6,
            )
        # NVFP4 dashed
        l_nv = chin_loss(fit, n_grid, t_grid, k=k4)
        ax.plot(n_grid / 1e6, l_nv, color=col, ls="--", lw=1.45, alpha=0.85, zorder=4)
        n_opt_nv = chin_opt_N(fit, c, k=k4)
        if n_grid.min() <= n_opt_nv <= n_grid.max():
            ax.plot(
                n_opt_nv / 1e6,
                chin_loss(fit, n_opt_nv, c / (6.0 * n_opt_nv), k=k4),
                "*",
                mfc="white",
                mec=col,
                mew=1.0,
                ms=9.5,
                zorder=6,
            )

    # T / N = 20 reference (BF16 pooled curve)
    ax.plot(n_grid / 1e6, chin_loss(fit, n_grid, 20.0 * n_grid, k=1.0), ":", color=INK, lw=1.2, label="T / N = 20")

    ax.set(
        xscale="log",
        xlim=(4.5, 60),
        ylim=(0.48, 0.86),
        xlabel="Parameters (millions)",
        ylabel="Fitted holdout NLL (nats)",
        title="B. IsoFLOP sections (pooled fit)",
    )
    ax.text(
        0.04,
        0.05,
        f"Pooled fit ($E=0.412$):\n"
        f"$\\alpha={fit['alpha']:.3f},\\ \\beta={fit['beta']:.3f}$\n"
        f"$N_{{\\mathrm{{eff}}}}/N = {k4:.4f}$\n"
        f"RMSE = {fit['rmse']:.4f} nats",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f9fa", edgecolor="#cfd8de", lw=0.7),
    )
    iso_handles = [Line2D([], [], color=c, lw=1.7, label=f"{l} FLOPs") for c, l in zip(b_colors, b_labels)]
    iso_handles += [
        Line2D([], [], color=INK, ls=":", lw=1.2, label="T / N = 20"),
        Line2D([], [], color=INK, ls="-", lw=1.5, label="BF16 (solid)"),
        Line2D([], [], color=INK, ls="--", lw=1.5, label="NVFP4 (dashed)"),
    ]
    ax.legend(handles=iso_handles, loc="upper left", fontsize=7.5, handlelength=1.6, ncol=2, columnspacing=0.9)

    # --- Panel C: Head-to-head Pretraining Frontier ---
    ax = axes[2]
    cost = np.geomspace(1e17, 3e18, 200)
    n_min, n_max = 5.1e6, 5.2e7

    def frontier_loss(cost_arr, k=1.0, speedup=1.0):
        c_eff = cost_arr * speedup
        n_opt = np.clip(chin_opt_N(fit, c_eff, k=k), n_min, n_max)
        return chin_loss(fit, n_opt, c_eff / (6.0 * n_opt), k=k)

    y_bf = frontier_loss(cost, k=1.0, speedup=1.0)
    y_nv1 = frontier_loss(cost, k=k4, speedup=1.0)
    y_nv_hw = frontier_loss(cost, k=k4, speedup=1.59)

    ax.plot(cost, y_bf, color=COL["bf16"], ls="-", lw=2.1, label="BF16 (1.0×)")
    ax.plot(cost, y_nv1, color=COL["nvfp4"], ls="-", lw=2.0, label="E2E NVFP4 (1.0× iso-FLOPs)")
    ax.plot(cost, y_nv_hw, color=COL["nvfp4"], ls="--", lw=2.0, label="E2E NVFP4 (1.59× GB200 E2E)")
    ax.fill_between(cost, y_nv_hw, y_bf, color=COL["nvfp4"], alpha=0.08, lw=0)

    # Annotate gap at 4e17 FLOPs
    c_ann = 4e17
    yb = frontier_loss(np.array([c_ann]), k=1.0, speedup=1.0)[0]
    yn1 = frontier_loss(np.array([c_ann]), k=k4, speedup=1.0)[0]
    yn2 = frontier_loss(np.array([c_ann]), k=k4, speedup=1.59)[0]
    ax.annotate(
        f"+{(yn1 - yb)*1000:.1f} mnat\n(iso-FLOPs)",
        xy=(c_ann, yn1),
        xytext=(5.5e17, yn1 + 0.025),
        fontsize=7.6,
        color=COL["nvfp4"],
        arrowprops=dict(arrowstyle="->", color=COL["nvfp4"], lw=0.8),
    )
    ax.annotate(
        f"{(yn2 - yb)*1000:.1f} mnat\n(at 1.59× E2E)",
        xy=(c_ann, yn2),
        xytext=(1.25e17, yn2 - 0.036),
        fontsize=7.6,
        color=COL["nvfp4"],
        arrowprops=dict(arrowstyle="->", color=COL["nvfp4"], lw=0.8),
    )
    ax.text(
        0.04,
        0.05,
        f"Break-even speedup:\n$S^* = 1 / (N_{{\\mathrm{{eff}}}}/N) = {1.0/k4:.2f}\\times$",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f9fa", edgecolor="#cfd8de", lw=0.7),
    )

    ax.set(
        xscale="log",
        xlim=(1e17, 3e18),
        ylim=(0.48, 0.68),
        xlabel="Compute budget (BF16-equivalent FLOPs)",
        ylabel="Minimum fitted holdout NLL (nats)",
        title="C. Compute-optimal pretraining frontier",
    )
    ax.legend(loc="upper right", fontsize=8.0, handlelength=1.8)

    fig.suptitle(
        "Pretraining scaling on common holdout: BF16 vs. E2E NVFP4",
        x=0.045,
        y=0.985,
        ha="left",
        fontsize=13.5,
        fontweight="semibold",
    )
    note = (
        "All 27 BF16 and 17 NVFP4 checkpoints re-evaluated on identical holdout shards (raw.45997 + raw.45998). "
        "Curves use a pooled shared-exponent Chinchilla fit (fixed E = 0.412, N_eff / N = 0.7790).\n"
        "Stars in B mark analytical optima N*(C) within [5M, 50M]. Frontier in C clips N*(C) to the measured [5M, 50M] range."
    )
    fig.text(0.045, 0.012, note, ha="left", va="bottom", fontsize=7.6, color="#4a5c6a")
    fig.tight_layout(rect=(0.01, 0.08, 0.99, 0.925), w_pad=2.0)

    fig.savefig(OUT_SVG, dpi=180, metadata={"Date": None})
    OUT_SVG.write_text("\n".join(line.rstrip() for line in OUT_SVG.read_text().splitlines()) + "\n")
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_SVG} and {OUT_PNG}")


if __name__ == "__main__":
    main()
