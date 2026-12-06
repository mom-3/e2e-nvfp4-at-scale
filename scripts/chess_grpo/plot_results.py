"""Generate publication-grade figures for E2E Low-Precision x Async Lag RL."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CACHE = Path("/tmp/grpo-160-cache")
OUT = Path("/home/underfrog/pre2post-chess/figures")
OUT.mkdir(parents=True, exist_ok=True)

PRECISIONS = ["bf16", "e4m3", "nvfp4", "rollout-nvfp4"]
LABELS = {
    "bf16": "E2E BF16",
    "e4m3": "E2E FP8 (E4M3 128×128)",
    "nvfp4": "E2E NVFP4 (block-16)",
    "rollout-nvfp4": "Rollout-Only BF16→NVFP4",
}
COLORS = {
    "bf16": "#1f77b4",
    "e4m3": "#2ca02c",
    "nvfp4": "#d62728",
    "rollout-nvfp4": "#ff7f0e",
}
MARKERS = {"bf16": "o", "e4m3": "s", "nvfp4": "^", "rollout-nvfp4": "D"}
LAGS = [0, 2, 4, 8, 16, 32, 64]
TIERS = ["B1", "B2", "B3", "B4", "B5"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 220,
})


def _arm_dir(precision, lag):
    if precision == "rollout-nvfp4":
        return CACHE / "rollout-nvfp4" / "bf16" / f"lag-{lag}" / "seed-42"
    return CACHE / precision / f"lag-{lag}" / "seed-42"


def load_metrics(precision, lag):
    path = _arm_dir(precision, lag) / "metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return sorted(rows, key=lambda r: r.get("step", 0))


def load_full_eval(precision, lag):
    path = _arm_dir(precision, lag) / "full_eval.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def plot_fig1_mechanisms():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    x_pos = np.arange(len(LAGS))

    for p in PRECISIONS:
        kl_med, kl_q25, kl_q75 = [], [], []
        ess_med, ess_q25, ess_q75 = [], [], []
        drift_med, drift_q25, drift_q75 = [], [], []

        for lag in LAGS:
            rows = load_metrics(p, lag)
            tail = rows[-32:] if len(rows) >= 32 else rows
            kls = [r["rollout_corr/kl_k3"] for r in tail if "rollout_corr/kl_k3" in r]
            esss = [r["rollout_corr/ess_fraction"] for r in tail if "rollout_corr/ess_fraction" in r]
            drifts = [r["actor/logit_drift_rel_l2"] for r in tail if "actor/logit_drift_rel_l2" in r]

            for arr, med, q25, q75 in (
                (kls, kl_med, kl_q25, kl_q75),
                (esss, ess_med, ess_q25, ess_q75),
                (drifts, drift_med, drift_q25, drift_q75),
            ):
                if arr:
                    med.append(np.median(arr))
                    q25.append(np.percentile(arr, 25))
                    q75.append(np.percentile(arr, 75))
                else:
                    med.append(np.nan)
                    q25.append(np.nan)
                    q75.append(np.nan)

        kw = dict(color=COLORS[p], marker=MARKERS[p], linewidth=2.0, markersize=6, label=LABELS[p])
        axes[0].plot(x_pos, kl_med, **kw)
        axes[0].fill_between(x_pos, kl_q25, kl_q75, color=COLORS[p], alpha=0.14)

        axes[1].plot(x_pos, ess_med, **kw)
        axes[1].fill_between(x_pos, ess_q25, ess_q75, color=COLORS[p], alpha=0.14)

        axes[2].plot(x_pos, drift_med, **kw)
        axes[2].fill_between(x_pos, drift_q25, drift_q75, color=COLORS[p], alpha=0.14)

    axes[0].set_yscale("log")
    axes[0].set_title("Rollout-to-Learner KL (Schulman $k_3$)")
    axes[0].set_ylabel("KL $k_3$ (median ± IQR, steps 129–160)")

    axes[1].set_title("Effective Sample Size (ESS Fraction)")
    axes[1].set_ylabel("ESS / Policy Tokens")
    axes[1].set_ylim(0.85, 1.005)

    axes[2].set_yscale("log")
    axes[2].set_title("Single-Step Logit Drift (Relative $L_2$)")
    axes[2].set_ylabel("Relative $L_2$ Logit Drift")

    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(s) for s in LAGS])
        ax.set_xlabel("Async Policy Lag $S$ (updates)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("E2E Low-Precision × Async Lag: Off-Policy Mismatch & Stability (50M Chess GRPO, 160 Steps)", y=1.10, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_precision_lag_mechanisms.png", bbox_inches="tight")
    plt.close(fig)


def ema(values, alpha=0.15):
    out = []
    cur = values[0]
    for v in values:
        cur = alpha * v + (1 - alpha) * cur
        out.append(cur)
    return np.array(out)


def plot_fig2_dynamics():
    show_lags = [0, 16, 64]
    fig, axes = plt.subplots(2, len(show_lags), figsize=(13.5, 6.2), sharex=True)

    for col, lag in enumerate(show_lags):
        for p in PRECISIONS:
            rows = load_metrics(p, lag)
            steps = [r["step"] for r in rows if "rollout_corr/kl_k3" in r]
            kls = [max(r["rollout_corr/kl_k3"], 1e-6) for r in rows if "rollout_corr/kl_k3" in r]
            ess = [r["rollout_corr/ess_fraction"] for r in rows if "rollout_corr/ess_fraction" in r]
            if not steps:
                continue
            axes[0, col].plot(steps, ema(kls, 0.2), color=COLORS[p], linewidth=2.0, label=LABELS[p])
            axes[0, col].plot(steps, kls, color=COLORS[p], alpha=0.18, linewidth=0.8)

            axes[1, col].plot(steps, ema(ess, 0.2), color=COLORS[p], linewidth=2.0, label=LABELS[p])
            axes[1, col].plot(steps, ess, color=COLORS[p], alpha=0.18, linewidth=0.8)

        axes[0, col].set_yscale("log")
        axes[0, col].set_title(f"Async Lag $S = {lag}$")
        axes[1, col].set_ylim(0.80, 1.005)
        axes[1, col].set_xlabel("GRPO Learner Update")

    axes[0, 0].set_ylabel("Schulman $k_3$ KL (EMA)")
    axes[1, 0].set_ylabel("ESS Fraction (EMA)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Bounded Stability Across 160 GRPO Updates — Zero Collapse Even at E2E NVFP4 Lag 64", y=1.07, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_training_stability_160steps.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_full_eval():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel A: Overall Pass@1 and Pass@8 vs Lag for completed full_eval.json
    x_pos = np.arange(len(LAGS))
    for p in PRECISIONS:
        p1, p8, xs = [], [], []
        for idx, lag in enumerate(LAGS):
            fe = load_full_eval(p, lag)
            if fe is None:
                continue
            m = fe["metrics"]
            xs.append(idx)
            p1.append(m["val-chess/overall/pass@1"])
            p8.append(m["val-chess/overall/pass@8"])
        if xs:
            axes[0].plot(xs, p1, color=COLORS[p], marker=MARKERS[p], linewidth=2.2, markersize=7, label=f"{LABELS[p]} (Pass@1)")
            axes[0].plot(xs, p8, color=COLORS[p], marker=MARKERS[p], linewidth=1.8, linestyle="--", markersize=6, alpha=0.85, label=f"{LABELS[p]} (Pass@8)")

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([str(s) for s in LAGS])
    axes[0].set_xlabel("Async Policy Lag $S$ (updates)")
    axes[0].set_ylabel("Accuracy (1,484-Puzzle Full Benchmark)")
    axes[0].set_title("Full Benchmark Pass@1 (solid) & Pass@8 (dashed)")
    axes[0].set_ylim(0.15, 0.55)
    axes[0].legend(frameon=False, fontsize=8, ncol=1, loc="lower left")

    # Panel B: B1-B5 difficulty tier breakdown at lag=0 (BF16 vs NVFP4, plus E4M3 if ready)
    tier_x = np.arange(len(TIERS))
    width = 0.25
    avail = [p for p in PRECISIONS if load_full_eval(p, 0) is not None]
    offsets = np.linspace(-width * (len(avail) - 1) / 2, width * (len(avail) - 1) / 2, len(avail))
    for off, p in zip(offsets, avail):
        fe = load_full_eval(p, 0)
        m = fe["metrics"]
        p1 = [m[f"val-chess/{t}/pass@1"] for t in TIERS]
        p8 = [m[f"val-chess/{t}/pass@8"] for t in TIERS]
        axes[1].bar(tier_x + off, p1, width=width * 0.9, color=COLORS[p], alpha=0.9, label=f"{LABELS[p]} Pass@1")
        axes[1].plot(tier_x + off, p8, color=COLORS[p], marker=MARKERS[p], linestyle="none", markersize=7, markeredgecolor="black", markeredgewidth=0.6, label=f"{LABELS[p]} Pass@8")

    axes[1].set_xticks(tier_x)
    axes[1].set_xticklabels(TIERS)
    axes[1].set_xlabel("Chess Puzzle Difficulty Tier (B1 = Easiest, B5 = Hardest)")
    axes[1].set_ylabel("Accuracy (Full Benchmark, Lag 0)")
    axes[1].set_title("B1–B5 Difficulty Breakdown (Bars = Pass@1, Markers = Pass@8)")
    axes[1].set_ylim(0.0, 0.98)
    axes[1].legend(frameon=False, fontsize=8)

    fig.suptitle("Full 1,484-Puzzle Benchmark Evaluation (Completed Arms at Step 160)", y=1.04, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_full_benchmark_tiers.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig1_mechanisms()
    plot_fig2_dynamics()
    plot_fig3_full_eval()
    print("Generated figures in", OUT)
