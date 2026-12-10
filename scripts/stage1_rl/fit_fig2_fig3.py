#!/usr/bin/env python3
"""Parse all 18 Stage 1 Sync GRPO runs, fit Fig. 2 (f(L_pt), g(N,T), Sigmoid A_inf)
and Fig. 3 (Sync Iso-GPU-hours frontier & optimal rho_RL), and save SVG figures."""

import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/underfrog/pre2post-chess")
MANIFEST = json.loads((ROOT / "results" / "sft_manifest_18.json").read_text())
RL_DIR = ROOT / "results" / "stage1_sync_rl"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Active dense non-embedding parameter counts (Qwen3 chess configs)
N_MAP = {"10m": 10e6, "20m": 20e6, "50m": 47.24e6}
N_B3, N_B4 = 267, 288


def parse_tokens(name: str) -> float:
    m = re.search(r"_([0-9.]+)B_", name)
    return float(m.group(1)) * 1e9


def parse_run(ckpt: dict) -> dict:
    name = ckpt["name"]
    size = ckpt["size"]
    prec = ckpt["precision"]
    L_pt = float(ckpt["pretrain_val_loss"])
    N = N_MAP[size]
    T = parse_tokens(name)
    d = RL_DIR / name

    fe = json.loads((d / "full_eval.json").read_text())
    fe_m = fe["metrics"]
    final_b3b4_p1 = (N_B3 * fe_m["val-chess/B3/pass@1"] + N_B4 * fe_m["val-chess/B4/pass@1"]) / (N_B3 + N_B4)

    # Parse train.log for per-step token counts and every-50-step B3/B4 validation
    log = (d / "train.log").read_text(errors="ignore")

    # Step 0 initial validation
    r0_b3 = r0_b4 = None
    m0_b3 = re.search(r"'val-core/test_B3/reward/mean@1':\s*(?:np\.float64\()?([0-9.eE+-]+)", log)
    m0_b4 = re.search(r"'val-core/test_B4[^']*?/reward/mean@1':\s*(?:np\.float64\()?([0-9.eE+-]+)", log)
    if m0_b3 and m0_b4:
        r0_b3, r0_b4 = float(m0_b3.group(1)), float(m0_b4.group(1))
        r0 = (N_B3 * r0_b3 + N_B4 * r0_b4) / (N_B3 + N_B4)
    else:
        r0 = None

    # Per-step lines: extract step, rollout tokens, and val-core B3/B4 if present
    step_tokens = {}
    val_points = {}
    if r0 is not None:
        val_points[0] = r0

    for line in log.splitlines():
        if "step:" not in line:
            continue
        ms = re.search(r"\bstep:(\d+)\b", line)
        if not ms:
            continue
        step = int(ms.group(1))
        # Rollout tokens per step: 128 rollouts * (prompt_len + response_len)
        msq = re.search(r"global_seqlen/mean:([0-9.]+)", line)
        if msq:
            step_tokens[step] = float(msq.group(1))
        elif step not in step_tokens:
            step_tokens[step] = 128.0 * 480.0

        vb3 = re.search(r"val-core/test_B3/reward/mean@1:([0-9.eE+-]+)", line)
        vb4 = re.search(r"val-core/test_B4[^:]*?/reward/mean@1:([0-9.eE+-]+)", line)
        if vb3 and vb4:
            val_points[step] = (N_B3 * float(vb3.group(1)) + N_B4 * float(vb4.group(1))) / (N_B3 + N_B4)

    r0 = val_points.get(0, r0)
    # Compute cumulative RL FLOPs C_RL = 10 * N * sum(T_rollout) (Pavel Appendix D)
    sorted_steps = sorted(step_tokens.keys())
    cum_flops = {}
    running_toks = 0.0
    avg_toks = np.mean(list(step_tokens.values())) if step_tokens else 128.0 * 480.0
    max_s = max(val_points.keys()) if val_points else (max(sorted_steps) if sorted_steps else 0)
    for s in range(1, max_s + 1):
        running_toks += step_tokens.get(s, avg_toks)
        cum_flops[s] = 10.0 * N * running_toks

    traj = []
    for s in sorted(val_points.keys()):
        if s >= 50 and s in cum_flops:
            traj.append({"step": s, "C_rl": cum_flops[s], "log10_C": math.log10(cum_flops[s]), "b3b4": val_points[s]})

    return {
        "name": name, "size": size, "precision": prec, "N": N, "T": T, "L_pt": L_pt,
        "R0": r0, "final_b3b4_p1": final_b3b4_p1,
        "final_overall_p1": fe_m["val-chess/overall/pass@1"],
        "final_overall_p8": fe_m["val-chess/overall/pass@8"],
        "full_eval": fe_m,
        "traj": traj,
    }


def fit_offset_exp(L, R):
    def fn(x, gamma, alpha, beta):
        return gamma + alpha * np.exp(-beta * x)
    p0 = [0.01, 50.0, 10.0]
    popt, _ = curve_fit(fn, L, R, p0=p0, bounds=([0.0, 1e-4, 0.5], [0.5, 1e6, 30.0]), maxfev=20000)
    pred = fn(L, *popt)
    ss_res = np.sum((R - pred) ** 2)
    ss_tot = np.sum((R - np.mean(R)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return popt, r2, np.sqrt(np.mean((R - pred) ** 2))


def fit_sigmoid(logC, R, R0):
    def fn(x, A_inf, x_mid, gamma):
        return R0 + (A_inf - R0) / (1.0 + np.exp(-gamma * (x - x_mid)))
    p0 = [max(R) + 0.05, np.median(logC), 2.5]
    try:
        popt, _ = curve_fit(fn, logC, R, p0=p0, bounds=([max(R), logC.min() - 1.0, 0.3], [0.85, logC.max() + 2.0, 15.0]), maxfev=20000)
        return float(popt[0]), float(popt[1]), float(popt[2])
    except Exception:
        return None, None, None


def main():
    runs = [parse_run(c) for c in MANIFEST["checkpoints"]]

    # Determine empirical overlapping midpoint log10(C_ref) across all 18 runs
    lo = max(r["traj"][0]["log10_C"] for r in runs if r["traj"])
    hi = min(r["traj"][-1]["log10_C"] for r in runs if r["traj"])
    log10_C_ref = 0.5 * (lo + hi)
    print(f"Empirical overlapping log10(C_RL) range: [{lo:.3f}, {hi:.3f}] -> anchor log10(C_ref) = {log10_C_ref:.3f} (C_ref = {10**log10_C_ref:.2e} FLOPs)\n")

    # Fit per-run local log-linear R(C) = R_ref + B * (log10 C - log10 C_ref)
    print(f"{'Run':<18} {'L_pt':>6} {'R0':>6} {'R_ref':>7} {'Slope B':>8} {'Fin B3B4':>9} {'Fin All':>8} {'A_inf':>7}")
    print("-" * 78)
    for r in runs:
        xs = np.array([p["log10_C"] for p in r["traj"]])
        ys = np.array([p["b3b4"] for p in r["traj"]])
        dx = xs - log10_C_ref
        B, R_ref = np.polyfit(dx, ys, 1)
        r["R_ref"] = float(R_ref)
        r["B"] = float(B)
        if r["size"] in ("10m", "20m") and r["R0"] is not None:
            A_inf, x_mid, gam = fit_sigmoid(xs, ys, r["R0"])
            r["A_inf"] = A_inf
        else:
            r["A_inf"] = None
        a_s = f"{r['A_inf']*100:5.1f}%" if r["A_inf"] is not None else "    - "
        r0_s = f"{r['R0']*100:5.1f}%" if r["R0"] is not None else "   - "
        print(f"{r['name']:<18} {r['L_pt']:6.4f} {r0_s:>6} {r['R_ref']*100:6.2f}% {r['B']:8.4f} {r['final_b3b4_p1']*100:8.2f}% {r['final_overall_p1']*100:7.2f}% {a_s:>7}")

    # Fit f_p(L_pt) and g_p(N, T) per precision
    fits = {}
    for prec in ("bf16", "nvfp4"):
        sub = [r for r in runs if r["precision"] == prec]
        L = np.array([r["L_pt"] for r in sub])
        Rref = np.array([r["R_ref"] for r in sub])
        B = np.array([r["B"] for r in sub])
        logT = np.array([math.log10(r["T"]) for r in sub])
        logN = np.array([math.log10(r["N"]) for r in sub])

        popt_f, r2_f, rmse_f = fit_offset_exp(L, Rref)
        rho_f, _ = spearmanr(L, Rref)

        # Joint linear fit g(N, T) = c0 + cT * log10(T) + cN * log10(N)
        X = np.column_stack([np.ones_like(logT), logT, logN])
        coef_g, _, _, _ = np.linalg.lstsq(X, B, rcond=None)
        pred_B = X @ coef_g
        r2_g = 1.0 - np.sum((B - pred_B) ** 2) / np.sum((B - np.mean(B)) ** 2)
        rmse_g = float(np.sqrt(np.mean((B - pred_B) ** 2)))

        fits[prec] = {
            "f_params": [float(x) for x in popt_f], "f_r2": float(r2_f), "f_rmse": float(rmse_f), "f_spearman": float(rho_f),
            "g_params": [float(x) for x in coef_g], "g_r2": float(r2_g), "g_rmse": rmse_g,
        }
        print(f"\n[{prec.upper()}] f(L) = {popt_f[0]:.4f} + {popt_f[1]:.2f}*exp(-{popt_f[2]:.2f}*L)  R²={r2_f:.3f}, Spearman={rho_f:.3f}, RMSE={rmse_f:.4f}")
        print(f"[{prec.upper()}] g(N,T) = {coef_g[0]:.4f} + {coef_g[1]:.4f}*log10(T) + {coef_g[2]:.4f}*log10(N)  R²={r2_g:.3f}, RMSE={rmse_g:.4f}")

    # Save summary JSON
    out_json = ROOT / "results" / "stage1_sync_rl_summary.json"
    out_json.write_text(json.dumps({"log10_C_ref": log10_C_ref, "fits": fits, "runs": runs}, indent=2))
    print(f"\nSaved {out_json}")

    # --- Plot Fig. 2 (4 panels) ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    colors = {"bf16": "#1f77b4", "nvfp4": "#d62728"}
    markers = {"10m": "o", "20m": "s", "50m": "^"}

    # (a) R_ref vs L_pt
    ax = axes[0, 0]
    L_grid = np.linspace(0.50, 0.70, 100)
    for prec in ("bf16", "nvfp4"):
        sub = [r for r in runs if r["precision"] == prec]
        for sz in ("10m", "20m", "50m"):
            s2 = [r for r in sub if r["size"] == sz]
            ax.scatter([r["L_pt"] for r in s2], [r["R_ref"] * 100 for r in s2],
                       c=colors[prec], marker=markers[sz], s=60, alpha=0.85,
                       label=f"{prec.upper()} {sz.upper()}")
        g, a, b = fits[prec]["f_params"]
        ax.plot(L_grid, (g + a * np.exp(-b * L_grid)) * 100, c=colors[prec], lw=2,
                label=f"{prec.upper()} fit ($R^2$={fits[prec]['f_r2']:.2f})")
    ax.set_xlabel("Pretraining Val Loss $L_{\\mathrm{pt}}$")
    ax.set_ylabel(f"B3–B4 Pass@1 at $C_{{\\mathrm{{ref}}}}=10^{{{log10_C_ref:.2f}}}$ (%)")
    ax.set_title("(a) Pretrain-to-RL Interface $f(L_{\\mathrm{pt}})$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    # (b) Local RL Slope B vs log10(T) + linear trend lines
    ax = axes[0, 1]
    t_grid = np.linspace(8.8, 10.15, 100)
    for prec in ("bf16", "nvfp4"):
        sub = [r for r in runs if r["precision"] == prec]
        for sz in ("10m", "20m", "50m"):
            s2 = [r for r in sub if r["size"] == sz]
            ax.scatter([math.log10(r["T"]) for r in s2], [r["B"] * 100 for r in s2],
                       c=colors[prec], marker=markers[sz], s=60, alpha=0.85,
                       label=f"{prec.upper()} {sz.upper()}")
        xs_t = np.array([math.log10(r["T"]) for r in sub])
        ys_b = np.array([r["B"] * 100 for r in sub])
        m_b, b_b = np.polyfit(xs_t, ys_b, 1)
        ax.plot(t_grid, m_b * t_grid + b_b, c=colors[prec], lw=2, linestyle="--",
                label=f"{prec.upper()} trend ({m_b:+.2f} pp/dec)")
    ax.axhline(0.0, color="gray", lw=1, ls=":")
    ax.set_xlabel("Pretraining Tokens $\\log_{10} T$")
    ax.set_ylabel("Local RL Slope $B_{N,T}$ (pp / decade)")
    ax.set_title("(b) RL Learning Slope $g(N, T)$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    # (c) 10M & 20M Sigmoid Ceiling A_inf vs L_pt + linear trend lines
    ax = axes[1, 0]
    L_sub = np.linspace(0.54, 0.70, 100)
    for prec in ("bf16", "nvfp4"):
        sub = [r for r in runs if r["precision"] == prec and r["A_inf"] is not None]
        for sz in ("10m", "20m"):
            s2 = [r for r in sub if r["size"] == sz]
            ax.scatter([r["L_pt"] for r in s2], [r["A_inf"] * 100 for r in s2],
                       c=colors[prec], marker=markers[sz], s=70, alpha=0.85,
                       label=f"{prec.upper()} {sz.upper()}")
        xs_l = np.array([r["L_pt"] for r in sub])
        ys_a = np.array([r["A_inf"] * 100 for r in sub])
        m_a, b_a = np.polyfit(xs_l, ys_a, 1)
        r2_a = 1.0 - np.sum((ys_a - (m_a * xs_l + b_a)) ** 2) / np.sum((ys_a - ys_a.mean()) ** 2)
        ax.plot(L_sub, m_a * L_sub + b_a, c=colors[prec], lw=2,
                label=f"{prec.upper()} $A_\\infty$ fit ($R^2$={r2_a:.2f})")
    ax.set_xlabel("Pretraining Val Loss $L_{\\mathrm{pt}}$")
    ax.set_ylabel("Fitted Sigmoid Ceiling $A_\\infty$ (B3–B4 %)")
    ax.set_title("(c) 10M/20M Sigmoid Ceiling (Slope vs Ceiling Penalty)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    # (d) Final B3-B4 Pass@1 vs L_pt + exponential fits
    ax = axes[1, 1]
    for prec in ("bf16", "nvfp4"):
        sub = [r for r in runs if r["precision"] == prec]
        for sz in ("10m", "20m", "50m"):
            s2 = [r for r in sub if r["size"] == sz]
            ax.scatter([r["L_pt"] for r in s2], [r["final_b3b4_p1"] * 100 for r in s2],
                       c=colors[prec], marker=markers[sz], s=60, alpha=0.85,
                       label=f"{prec.upper()} {sz.upper()}")
        xs_l = np.array([r["L_pt"] for r in sub])
        ys_fin = np.array([r["final_b3b4_p1"] for r in sub])
        popt_fin, r2_fin, _ = fit_offset_exp(xs_l, ys_fin)
        ax.plot(L_grid, (popt_fin[0] + popt_fin[1] * np.exp(-popt_fin[2] * L_grid)) * 100,
                c=colors[prec], lw=2, label=f"{prec.upper()} fit ($R^2$={r2_fin:.2f})")
    ax.set_xlabel("Pretraining Val Loss $L_{\\mathrm{pt}}$")
    ax.set_ylabel("Final B3–B4 Pass@1 (%, n=8)")
    ax.set_title("(d) Final Post-RL B3–B4 Performance")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_rl_scaling.svg")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig2_rl_scaling.svg'}")

    # --- Plot Fig. 3: Sync Iso-GPU-hours Frontier & Optimal rho_RL (Blackwell GB300 Roofline) ---
    # Phase 1 Chinchilla fits (E=0.412): BF16 vs E2E NVFP4 (N_eff/N = 0.645)
    # Using our fitted Chinchilla loss L_p(N, T) and Stage 1 joint RL law R_p(N, T, C_rl)
    # GB300 roofline effective throughput multipliers relative to BF16:
    # Pretraining: NVFP4 F4+B8(MXFP8) ~ 2.0x BF16; RL Rollout (memory-bandwidth bound, 4.5 vs 16 bits/val): ~3.1x BF16 -> overall RL ~2.4x BF16
    speed_pt = {"bf16": 1.0, "nvfp4": 2.0}
    speed_rl = {"bf16": 1.0, "nvfp4": 2.4}
    # Effective N penalty from Fig. 1: N_eff/N = 0.645 for NVFP4
    # Reference Chinchilla params (Pavel Table 5 / our Fig 1):
    def L_chin(N, T, prec):
        N_eff = N * (0.645 if prec == "nvfp4" else 1.0)
        return 0.412 + 230.0 * (N_eff ** -0.475) + 1.45e5 * (T ** -0.572)

    # Convert FLOPs to normalized BF16-equivalent GPU-hours (1 unit = 1e18 BF16 FLOPs)
    H_grid = np.logspace(-0.5, 1.3, 40)  # 0.3 to 20 units of 1e18 BF16-eq FLOPs
    N_ladder = np.geomspace(10e6, 200e6, 20)
    rho_grid = np.linspace(0.05, 0.70, 40)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for prec in ("bf16", "nvfp4"):
        best_R, best_rho = [], []
        g_f, a_f, b_f = fits[prec]["f_params"]
        c0, cT, cN = fits[prec]["g_params"]
        for H in H_grid:
            C_tot_eq = H * 1e18
            top_r, top_rho = -1.0, 0.2
            for rho in rho_grid:
                C_pt_phys = (1.0 - rho) * C_tot_eq * speed_pt[prec]
                C_rl_phys = rho * C_tot_eq * speed_rl[prec]
                for N in N_ladder:
                    T = C_pt_phys / (6.0 * N)
                    if T < 0.5e9 or T > 50e9:
                        continue
                    L = L_chin(N, T, prec)
                    R_ref = g_f + a_f * math.exp(-b_f * L)
                    B = max(0.005, c0 + cT * math.log10(T) + cN * math.log10(N))
                    R_pred = R_ref + B * (math.log10(C_rl_phys) - log10_C_ref)
                    if R_pred > top_r:
                        top_r, top_rho = R_pred, rho
            best_R.append(top_r * 100)
            best_rho.append(top_rho * 100)
        axes[0].plot(H_grid, best_R, c=colors[prec], lw=2.5, label=f"{prec.upper()} (GB300 Roofline)")
        axes[1].plot(H_grid, best_rho, c=colors[prec], lw=2.5, label=f"{prec.upper()}")

    axes[0].set_xscale("log")
    axes[0].set_xlabel("Total Compute Budget (BF16-eq $10^{18}$ FLOPs / GPU-hours)")
    axes[0].set_ylabel("Optimal B3–B4 Pass@1 (%)")
    axes[0].set_title("(a) Sync Iso-GPU-Hours Frontier")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Total Compute Budget (BF16-eq $10^{18}$ FLOPs / GPU-hours)")
    axes[1].set_ylabel("Optimal RL Compute Share $\\rho_{\\mathrm{RL}}$ (%)")
    axes[1].set_title("(b) Optimal RL Share $\\rho_{\\mathrm{RL}}$")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_sync_frontier.svg")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig3_sync_frontier.svg'}")


if __name__ == "__main__":
    main()
