#!/usr/bin/env python3
"""Fit and plot Fig. 4 (Async Lag Degradation & Mismatch) and Fig. 5 (Compute Island Phase Diagram)."""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/underfrog/pre2post-chess")
S1_DIR = ROOT / "results" / "stage1_sync_rl"
S2_DIR = ROOT / "results" / "stage2_async_lag"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_eval(path: Path) -> dict:
    d = json.loads(path.read_text())
    m = d["metrics"]
    b3 = m["val-chess/B3/pass@1"]
    b4 = m["val-chess/B4/pass@1"]
    b34 = (b3 * 267 + b4 * 288) / 555.0
    b34_p8 = (m["val-chess/B3/pass@8"] * 267 + m["val-chess/B4/pass@8"] * 288) / 555.0
    return {
        "b34_pass1": b34,
        "b34_pass8": b34_p8,
        "overall_pass1": m["val-chess/overall/pass@1"],
        "overall_pass8": m["val-chess/overall/pass@8"],
        "tiers_pass1": {f"B{i}": m[f"val-chess/B{i}/pass@1"] for i in range(1, 6)},
        "step": d.get("checkpoint_step"),
    }


def main():
    lags = [0, 2, 4, 8, 16, 32, 64]

    bf16_50m = {0: load_eval(S1_DIR / "50m_9.2B_bf16" / "full_eval.json")}
    nvfp4_50m = {0: load_eval(S1_DIR / "50m_9.2B_nvfp4" / "full_eval.json")}
    for lag in lags[1:]:
        bf16_50m[lag] = load_eval(S2_DIR / f"50m_bf16_lag{lag}" / "full_eval.json")
        nvfp4_50m[lag] = load_eval(S2_DIR / f"50m_nvfp4_lag{lag}" / "full_eval.json")

    mismatch_50m = {
        0: load_eval(S2_DIR / "50m_mismatch_lag0" / "full_eval.json"),
        4: load_eval(S2_DIR / "50m_mismatch_lag4" / "full_eval.json"),
    }

    scale_20m = {
        "bf16": {
            0: load_eval(S1_DIR / "20m_11B_bf16" / "full_eval.json"),
            16: load_eval(S2_DIR / "20m_bf16_lag16" / "full_eval.json"),
        },
        "nvfp4": {
            0: load_eval(S1_DIR / "20m_11B_nvfp4" / "full_eval.json"),
            16: load_eval(S2_DIR / "20m_nvfp4_lag16" / "full_eval.json"),
        },
    }

    # Compute Interaction(Lag) = (R_bf16,0 - R_nv,lag) - [(R_bf16,0 - R_nv,0) + (R_bf16,0 - R_bf16,lag)]
    r_bf0 = bf16_50m[0]["b34_pass1"]
    r_nv0 = nvfp4_50m[0]["b34_pass1"]
    interactions = {}
    for lag in lags[1:]:
        r_bfl = bf16_50m[lag]["b34_pass1"]
        r_nvl = nvfp4_50m[lag]["b34_pass1"]
        inter = (r_bf0 - r_nvl) - ((r_bf0 - r_nv0) + (r_bf0 - r_bfl))
        interactions[lag] = inter

    # Grounded GB300 Compute Island Bandwidth Model
    # 50M model (~50.3M params): weight payload in bits
    # BF16: 16 bits/val -> 804.8 Mbits (~100.6 MB)
    # NVFP4: 4.5 bits/val (4b data + 8b/16b E4M3 scale) -> 226.4 Mbits (~28.3 MB), 3.556x smaller
    # On a 50M-scale Compute Island (or normalized to a 70B-scale island where weight-sync dominates):
    # Lag_p(B) = ceil(T_sync(p, B) / T_step) => continuous approximation Lag_p(B) = (bits_p / B) / T_step
    # For a 70B frontier model (1120 Gbits in BF16, 315 Gbits in NVFP4) with T_step = 2.0 s/step on GB300:
    # Lag_bf16(B) = 560 / B_Gbps,  Lag_nvfp4(B) = 157.5 / B_Gbps (exact 3.556x compression).
    # We plot vs normalized weight-sync bandwidth (or 70B-equivalent inter-island Gbps at 2s/step).
    bf16_coeff = 560.0   # lag = bf16_coeff / B_Gbps
    nvfp4_coeff = 560.0 / (16.0 / 4.5)  # 157.5

    def interp_lag(curve: dict, lag_val: float) -> float:
        xs = sorted(curve.keys())
        ys = [curve[x]["b34_pass1"] * 100.0 for x in xs]
        if lag_val <= xs[0]:
            return ys[0]
        if lag_val >= xs[-1]:
            return ys[-1]
        return float(np.interp(lag_val, xs, ys))

    bw_grid = np.geomspace(5.0, 400.0, 400)
    r_bf_bw = np.array([interp_lag(bf16_50m, bf16_coeff / b) for b in bw_grid])
    r_nv_bw = np.array([interp_lag(nvfp4_50m, nvfp4_coeff / b) for b in bw_grid])
    diff = r_nv_bw - r_bf_bw
    crossings = []
    for i in range(len(bw_grid) - 1):
        if diff[i] * diff[i + 1] <= 0 and diff[i] != diff[i + 1]:
            t = abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]))
            b_star = bw_grid[i] * (bw_grid[i + 1] / bw_grid[i]) ** t
            crossings.append(float(b_star))

    summary = {
        "50m_bf16": {str(k): v for k, v in bf16_50m.items()},
        "50m_nvfp4": {str(k): v for k, v in nvfp4_50m.items()},
        "50m_mismatch": {str(k): v for k, v in mismatch_50m.items()},
        "20m_scale_check": {
            p: {str(k): v for k, v in d.items()} for p, d in scale_20m.items()
        },
        "interaction_b34_pp": {str(k): round(v * 100.0, 3) for k, v in interactions.items()},
        "compute_island_70b_2s_step": {
            "compression_ratio": 16.0 / 4.5,
            "bf16_lag_coeff_gbps": bf16_coeff,
            "nvfp4_lag_coeff_gbps": nvfp4_coeff,
            "breakeven_bandwidth_gbps": [round(c, 2) for c in crossings],
        },
    }
    (ROOT / "results" / "stage2_async_lag_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # ---- Figure 4: Async Lag Degradation, Mismatch & Interaction ----
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=180)

    x_pos = np.arange(len(lags))
    bf_y = [bf16_50m[l]["b34_pass1"] * 100 for l in lags]
    nv_y = [nvfp4_50m[l]["b34_pass1"] * 100 for l in lags]

    ax = axes[0]
    ax.plot(x_pos, bf_y, "o-", color="#1f77b4", lw=2.2, ms=6, label="50M BF16")
    ax.plot(x_pos, nv_y, "s-", color="#d62728", lw=2.2, ms=6, label="50M E2E NVFP4")
    ax.plot([0, 2], [mismatch_50m[0]["b34_pass1"] * 100, mismatch_50m[4]["b34_pass1"] * 100],
            "x--", color="#555555", lw=1.8, ms=8, label="BF16-train + NVFP4-rollout (Mismatch)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(l) for l in lags])
    ax.set_xlabel("Async Policy Lag (steps)")
    ax.set_ylabel("B3–B4 pass@1 (%)")
    ax.set_title("(a) 50M Async Lag Sweep & Mismatch Collapse")
    ax.set_ylim(-0.5, 16.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="center right")

    ax = axes[1]
    bf_ov = [bf16_50m[l]["overall_pass1"] * 100 for l in lags]
    nv_ov = [nvfp4_50m[l]["overall_pass1"] * 100 for l in lags]
    ax.plot(x_pos, bf_ov, "o-", color="#1f77b4", lw=2.2, ms=6, label="50M BF16 (Overall B1–B5)")
    ax.plot(x_pos, nv_ov, "s-", color="#d62728", lw=2.2, ms=6, label="50M NVFP4 (Overall B1–B5)")
    ax.plot([0, 4], [scale_20m["bf16"][0]["b34_pass1"] * 100, scale_20m["bf16"][16]["b34_pass1"] * 100],
            "o:", color="#1f77b4", alpha=0.65, lw=1.8, label="20M BF16 (B3–B4)")
    ax.plot([0, 4], [scale_20m["nvfp4"][0]["b34_pass1"] * 100, scale_20m["nvfp4"][16]["b34_pass1"] * 100],
            "s:", color="#d62728", alpha=0.65, lw=1.8, label="20M NVFP4 (B3–B4)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(l) for l in lags])
    ax.set_xlabel("Async Policy Lag (steps)")
    ax.set_ylabel("pass@1 (%)")
    ax.set_title("(b) Overall B1–B5 & 20M Scale Check")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, loc="center right")

    ax = axes[2]
    inter_lags = lags[1:]
    inter_vals = [interactions[l] * 100 for l in inter_lags]
    colors = ["#2ca02c" if v < 0 else "#ff7f0e" for v in inter_vals]
    ax.bar(np.arange(len(inter_lags)), inter_vals, color=colors, alpha=0.85, width=0.6)
    ax.axhline(0, color="black", lw=1.0, ls="--")
    ax.set_xticks(np.arange(len(inter_lags)))
    ax.set_xticklabels([str(l) for l in inter_lags])
    ax.set_xlabel("Async Policy Lag (steps)")
    ax.set_ylabel("Interaction(Lag) (pp)")
    ax.set_title("(c) Precision × Lag Interaction (<0: Sub-additive)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_async_lag.svg")
    fig.savefig(FIG_DIR / "fig4_async_lag.png")
    plt.close(fig)

    # ---- Figure 5: Compute Island Phase Diagram (GB300 Bandwidth) ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=180)

    ax = axes[0]
    ax.loglog(bw_grid, bf16_coeff / bw_grid, color="#1f77b4", lw=2.2, label="BF16 (16 bits/val)")
    ax.loglog(bw_grid, nvfp4_coeff / bw_grid, color="#d62728", lw=2.2, label="E2E NVFP4 (4.5 bits/val, 3.56× smaller)")
    ax.axhline(16, color="#888888", ls=":", lw=1.2, label="BF16 cliff (lag=16)")
    ax.set_xlabel("Inter-Island Bandwidth B (Gbps, 70B @ 2s/step)")
    ax.set_ylabel("Effective Async Lag (steps)")
    ax.set_title("(a) Weight-Sync Compression Lowers Effective Lag")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    ax.semilogx(bw_grid, r_bf_bw, color="#1f77b4", lw=2.3, label="BF16 (large lag at low B)")
    ax.semilogx(bw_grid, r_nv_bw, color="#d62728", lw=2.3, label="E2E NVFP4 (3.56× smaller lag)")
    ax.fill_between(bw_grid, r_bf_bw, r_nv_bw, where=(r_nv_bw >= r_bf_bw),
                    color="#d62728", alpha=0.14, label="E2E NVFP4 wins")
    ax.fill_between(bw_grid, r_bf_bw, r_nv_bw, where=(r_bf_bw > r_nv_bw),
                    color="#1f77b4", alpha=0.10, label="BF16 wins")
    for c in crossings:
        ax.axvline(c, color="black", ls="--", lw=1.2)
        ax.text(c * 1.08, 10.6, f"B* ≈ {c:.1f} Gbps", fontsize=9, fontweight="bold")
    ax.set_xlabel("Inter-Island Bandwidth B (Gbps, 70B @ 2s/step)")
    ax.set_ylabel("50M B3–B4 pass@1 (%)")
    ax.set_title("(b) Compute Island Phase Diagram")
    ax.set_ylim(8.5, 14.8)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_compute_island.svg")
    fig.savefig(FIG_DIR / "fig5_compute_island.png")
    plt.close(fig)

    print("Saved results/stage2_async_lag_summary.json, figures/fig4_async_lag.{svg,png}, figures/fig5_compute_island.{svg,png}")
    print("Interactions (pp):", summary["interaction_b34_pp"])
    print("Break-even B* (Gbps):", summary["compute_island_70b_2s_step"]["breakeven_bandwidth_gbps"])


if __name__ == "__main__":
    main()
