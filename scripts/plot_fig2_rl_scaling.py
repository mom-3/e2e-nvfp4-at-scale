"""Redrawn Figure 2 (1x3 layout matching Fig 1): Pretraining and synchronous RL on chess puzzles.

Panel A: Final Post-RL B3-B4 pass@1 (n=8) vs. clean common-holdout NLL (raw.45997 + raw.45998).
Panel B: Net RL gain (Final n=8 minus SFT step-0, pp) vs. pretraining tokens (billions).
Panel C: Flagship 50M@9.2B online RL trajectories (BF16 vs. E2E NVFP4) with step-100 divergence callout.
"""

import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN_FITS = ROOT / "results" / "pavel_repro" / "run_fits.csv"
VAL_CSV = ROOT / "results" / "pavel_repro" / "validation.csv"
COMMON_JSON = ROOT / "results" / "audit3" / "common_fit_45997_45998.json"
OUT_SVG = ROOT / "figures" / "fig2_rl_scaling.svg"
OUT_PNG = ROOT / "figures" / "fig2_rl_scaling.png"

COL = {"bf16": "#176584", "nvfp4": "#bd522f"}
NAME = {"bf16": "BF16", "nvfp4": "E2E NVFP4"}
MARK = {"10m": "o", "20m": "s", "50m": "^"}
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


def expfit_pos(x, y):
    """Positive-offset exponential fit c0 + c1 * exp(-k * (x - xm)) with c0 >= 0, c1 >= 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm = x.mean()
    best = (np.inf, None)
    for k in np.geomspace(1.0, 60.0, 400):
        e = np.exp(-k * (x - xm))
        A = np.column_stack([np.ones_like(e), e])
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        if c[0] < 0 or c[1] < 0:
            c0 = 0.0
            c1 = max(0.0, float(np.dot(e, y) / np.dot(e, e)))
            c = np.array([c0, c1])
        mse = float(np.mean((A @ c - y) ** 2))
        if mse < best[0]:
            best = (mse, (c[0], c[1], k))
    return best[1], xm


def exp_predict(fit, x):
    (c0, c1, k), xm = fit
    return c0 + c1 * np.exp(-k * (np.asarray(x, float) - xm))


def scatter_pts(ax, rows, x, y, scale=100.0):
    for r, v, w in zip(rows, x, y):
        ax.scatter(
            v,
            w * scale,
            marker=MARK[r["size"]],
            s=40,
            facecolor=COL[r["precision"]],
            edgecolor="white",
            linewidth=0.55,
            zorder=4,
        )


def match_clean_lpt(r, ckpts):
    p = r["precision"]
    n = float(r["N"])
    t = float(r["T"])
    cands = [c for c in ckpts if c["precision"] == p and abs(c["N"] - n) / n < 0.05]
    best = min(cands, key=lambda c: abs(c["T"] - t))
    assert abs(best["T"] - t) / t < 0.05, f"Mismatch for {r['name']}: {t} vs {best['T']}"
    return best["L_pt"]


def main():
    ckpts = json.loads(COMMON_JSON.read_text())["checkpoints"]
    runs = list(csv.DictReader(RUN_FITS.open()))
    for r in runs:
        r["L_clean"] = match_clean_lpt(r, ckpts)
        for k in ("T", "N", "R0", "R_ref", "B", "B_half95", "final_B3B4"):
            r[k] = float(r[k])
        r["delta_rl"] = r["final_B3B4"] - r["R0"]

    val_rows = list(csv.DictReader(VAL_CSV.open()))
    val_by_run = {}
    for vr in val_rows:
        val_by_run.setdefault(vr["name"], []).append(
            (int(vr["step"]), (int(vr["B3_hits"]) + int(vr["B4_hits"])) / 554.0 * 100.0)
        )
    for k in val_by_run:
        val_by_run[k].sort()

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.65))

    # --- Panel A: Final Post-RL pass@1 vs clean holdout NLL ---
    ax = axes[0]
    for p in ("bf16", "nvfp4"):
        sub = [r for r in runs if r["precision"] == p]
        L = np.array([r["L_clean"] for r in sub])
        F = np.array([r["final_B3B4"] for r in sub])
        f = expfit_pos(L, F)
        grid = np.linspace(L.min(), L.max(), 120)
        ax.plot(grid, 100.0 * exp_predict(f, grid), color=COL[p], lw=1.9)
        scatter_pts(ax, sub, L, F)
    ax.set(
        title="A. Final post-RL pass@1 (n=8)",
        xlabel="Holdout pretraining NLL (nats, shards 45997+45998)",
        ylabel="Final B3–B4 pass@1 (%)",
        ylim=(0, 15.8),
    )

    # --- Panel B: Net RL gain (Final - SFT step 0) vs pretraining tokens ---
    ax = axes[1]
    for p in ("bf16", "nvfp4"):
        sub = [r for r in runs if r["precision"] == p]
        T_B = np.array([r["T"] / 1e9 for r in sub])
        D = np.array([r["delta_rl"] * 100.0 for r in sub])
        x = np.log10(T_B)
        slope, intercept = np.polyfit(x, D, 1)
        gx = np.linspace(x.min(), x.max(), 120)
        pred = intercept + slope * gx
        se = np.sqrt(np.sum((D - (intercept + slope * x)) ** 2) / (len(x) - 2))
        t_crit = 2.364624251  # two-sided 95%, df=7
        d = t_crit * se * np.sqrt(1.0 / len(x) + (gx - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
        ax.plot(10 ** gx, pred, color=COL[p], lw=1.9)
        ax.fill_between(10 ** gx, pred - d, pred + d, color=COL[p], alpha=0.11, lw=0)
        scatter_pts(ax, sub, T_B, np.array([r["delta_rl"] for r in sub]))
    ax.axhline(0.0, color=INK, ls=":", lw=0.9)
    ax.set(
        xscale="log",
        title="B. Net RL gain over SFT (Final − Step 0)",
        xlabel="Pretraining tokens (billions)",
        ylabel=r"$\Delta$ B3–B4 pass@1 (pp)",
        ylim=(-1.4, 8.2),
    )
    ax.set_xticks([1, 2, 3, 5, 10])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())

    # --- Panel C: Flagship 50M@9.2B online RL trajectories ---
    ax = axes[2]
    for p, rname in (("bf16", "50m_9.2B_bf16"), ("nvfp4", "50m_9.2B_nvfp4")):
        pts = val_by_run[rname]
        steps = np.array([s for s, _ in pts])
        vals = np.array([v for _, v in pts])
        # Binomial 1-SE band on 554 puzzles
        se_pct = np.sqrt((vals / 100.0) * (1.0 - vals / 100.0) / 554.0) * 100.0
        ax.fill_between(steps, vals - se_pct, vals + se_pct, color=COL[p], alpha=0.12, lw=0)
        ax.plot(
            steps,
            vals,
            color=COL[p],
            lw=2.15,
            marker="o",
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.45,
            zorder=4,
        )
    ax.axvline(100, color="#6d7f8c", ls="--", lw=1.0, zorder=2)
    ax.annotate(
        "Step 100: NVFP4 matches\nBF16 (~11.9%), then drifts",
        xy=(100, 11.91),
        xytext=(165, 13.9),
        fontsize=7.7,
        color=INK,
        arrowprops=dict(arrowstyle="->", color="#6d7f8c", lw=0.9),
    )
    ax.annotate(
        "BF16: 13.4%\n(14.0% n=8)",
        xy=(600, 13.36),
        xytext=(460, 14.3),
        fontsize=7.6,
        color=COL["bf16"],
        fontweight="semibold",
    )
    ax.annotate(
        "NVFP4: 9.8%\n(9.5% n=8)",
        xy=(600, 9.75),
        xytext=(445, 7.2),
        fontsize=7.6,
        color=COL["nvfp4"],
        fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=COL["nvfp4"], lw=0.8),
    )
    ax.set(
        title="C. Flagship 50M @ 9.2B online RL trajectory",
        xlabel="RL update step",
        ylabel="Online B3–B4 pass@1 (%)",
        xlim=(-15, 625),
        ylim=(5.5, 16.0),
    )

    # Global unified legend (top right, aligned with suptitle)
    global_handles = [
        Line2D([], [], color=COL["bf16"], lw=2.2, label="BF16"),
        Line2D([], [], color=COL["nvfp4"], lw=2.2, label="E2E NVFP4"),
        Line2D([], [], color=INK, marker="o", lw=0, ms=5.5, label="10M"),
        Line2D([], [], color=INK, marker="s", lw=0, ms=5.5, label="20M"),
        Line2D([], [], color=INK, marker="^", lw=0, ms=5.5, label="50M"),
    ]
    fig.legend(
        handles=global_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        ncol=5,
        fontsize=8.2,
        handlelength=1.4,
        columnspacing=1.0,
    )

    fig.suptitle(
        "Pretraining and synchronous RL (lag=0) on chess puzzles",
        x=0.045,
        y=0.985,
        ha="left",
        fontsize=13.5,
        fontweight="semibold",
    )
    note = (
        "All 18 synchronous GRPO runs (lag=0) plotted against clean common-holdout pretraining NLL (raw.45997 + raw.45998). "
        "Panel A shows final n=8 eval (555 puzzles) with positive-offset exponential fits; Panel B shows net RL gain over SFT step 0.\n"
        "Panel C shows the flagship 50M @ 9.2B online trajectories (554 puzzles, 1 rollout/puzzle every 50 steps; shading = ±1 binomial SE)."
    )
    fig.text(0.045, 0.012, note, ha="left", va="bottom", fontsize=7.5, color="#4a5c6a")
    fig.tight_layout(rect=(0.01, 0.08, 0.99, 0.915), w_pad=2.0)

    fig.savefig(OUT_SVG, dpi=180, metadata={"Date": None})
    OUT_SVG.write_text("\n".join(line.rstrip() for line in OUT_SVG.read_text().splitlines()) + "\n")
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_SVG} and {OUT_PNG}")


if __name__ == "__main__":
    main()
