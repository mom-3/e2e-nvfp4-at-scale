> For current priorities and run status, see the [Quant4 handoff](QUANT4.md). This document is a historical snapshot.

# E2E NVFP4 Scaling Laws (`pre2post-chess`) — Handoff (`2026-12-09T15:40Z`)

## 1. Project & Repo State
- **Repo**: `/home/underfrog/pre2post-chess` (`https://github.com/mom-3/e2e-nvfp4-at-scale`)
- **Branch / HEAD**: `main` (clean, all Phase 1 pretrain/anneal/Fig. 1/SFT manifests pushed).
- **Master Plan & Paper**:
  - Read `E2E-QUANT-SCALING-PLAN.md` for full scientific goals (RQ1 Pretraining Chinchilla, RQ2 Pretrain-to-RL Interface & Slope vs Ceiling Penalty, RQ3 Async RL Lag & Compute Island Phase Diagram).
  - **CRITICAL — Read Pavel Izmailov's paper deeply before starting RL**: `https://arxiv.org/pdf/2607.16097` (*Understanding Reasoning from Pretraining to Post-Training*, Shen, Li, Rahman, Sun, Goldblum, Telgarsky, Izmailov; local copy at `/tmp/2607.16097.pdf` and `/tmp/2607.16097.txt`). Pay close attention to Section 3 (Pretraining-to-RL scaling law $f(L_{\text{pt}})$, $g(N,T)$, $C_{\text{ref}}$, IsoFLOP) and Section 4.1 (B1–B5 difficulty-stratified Tail Discovery vs. Sharpening analysis).

---

## 2. GCP Rules & Current VM State
- **Active Project**: `memorylayers` (`--account=tpu-runner@memory-layers.iam.gserviceaccount.com`)
  - *(All edu/coupon projects `e2e-nvfp4-edu`, `e2e-nvfp4-edu-2`, `jz-rl-h100-4`, `jz-hpml` have billing disabled — do not use.)*
- **Quotas in `memorylayers/us-central1`**: `PREEMPTIBLE_NVIDIA_A100_GPUS: 64`, `NVIDIA_A100_GPUS: 16`, H100: 0.
- **CLI**: Always use `/snap/bin/gcloud` and SSH with `--internal-ip`.
- **NEVER TOUCH** unrelated VMs: `claude-dev`, `mihir-jump-ew4`, `vm3-learner`, `vm4-qwen4-gen`.
- **Active Experiment VMs**: **0 running (`$0/hr`)** — all pretraining, annealing, and SFT VMs have been cleanly deleted.

---

## 3. Completed Milestones (100% Verified in GCS & Repo)

### A. Phase 1 WSD Pretraining + 10% Linear Annealing (17/17 NVFP4 + 27/27 Pavel BF16)
All evaluated on the exact same held-out shard `raw.10733.npy` (`block_size=1024`):
- **5M NVFP4** (`results/summary_5m10m.json`): `2.2B: 0.6789` | `6.6B: 0.6539` | `11B: 0.6515`
- **10M NVFP4** (`results/summary_5m10m.json`): `0.92B: 0.6890` | `2.76B: 0.6167` | `4.60B: 0.6013` | `9.2B: 0.5885`
- **20M NVFP4** (`results/summary_20m.json`): `1.1B: 0.6443` | `2.2B: 0.5997` | `3.3B: 0.5854` | `5.5B: 0.5720` | `11B: 0.5571`
- **50M NVFP4** (`results/summary_50m.json`): `0.92B: 0.6040` (`1-sqrt` A/B: `0.6034`, `-0.0006`) | `1.84B: 0.5546` | `2.76B: 0.5374` | `4.60B: 0.5219` | `9.2B: 0.5087` (matches Pavel BF16 `9.2B: 0.5093`!)
- **Pavel BF16 Baseline** (`results/pavel_bf16_val_loss_27.json`): all 27 HF checkpoints across `5M/10M/20M/50M` from `pavelslab-nyu/Chess-Pretrain-Models` (`febdb56dda84459f7d0056581b22ace1f03df7d6`).
- **Fig. 1 Fitted & Pushed** (`figures/fig1_chinchilla.svg`):
  - Huber + L-BFGS (`E = 0.412` shared from Pavel Table 5):
  - BF16 (27 pts): $\alpha = 0.4747, \beta = 0.5722, \text{RMSE} = 0.0134$
  - E2E NVFP4 (17 pts): $\alpha = 0.5030, \beta = 0.5762, \text{RMSE} = 0.0086$
  - Shared $(\alpha, \beta)$: **$N_{\text{eff}}/N = 0.645$** (`RMSE = 0.0082`).

### B. Stage 1 SFT — 18/18 Checkpoints Complete & Verified in GCS
- Full manifest: `results/sft_manifest_18.json`
- GCS root: `gs://memorylayers/neon-chess-h100-50m/20261208/sft/*/sft_final.tar`
- Unified recipe: `shared-cot-long.tar` (87 shards, 3 epochs, `lr=3e-4`, `block_size=3072`, `cot_field=cot_by_method.trajectory_sep.cot_format_no_labels`):
  - **9 NVFP4 SFT** (`forward=nvfp4, backward=bf16`): `10M` (`0.92B, 2.76B, 9.2B`), `20M` (`1.1B, 3.3B, 11B`), `50M` (`0.92B, 2.76B, 9.2B`)
  - **9 Pavel BF16 SFT** (`bf16`): `10M` (`0.92B, 2.7B, 9.2B`), `20M` (`1.6B, 2.6B, 11B`), `50M` (`0.69B, 2.3B, 9.2B`)

### C. RL Dataset & High-Perf ML Optimizations Ready
- **Full Pavel RL Dataset (`62,288` puzzles)**: `gs://memorylayers/neon-chess-h100-50m/20261204/grpo-long-480-pavel62k/input/stage2-long-6532415-helper-pavel62k-v2.tgz` (excludes all 1,484 benchmark puzzles, `filter_overlong_prompts=True`).
- **Rollout optimizations** (`rl/verl/workers/rollout/hf_rollout.py`): opt-in `use_static_cache`, `compile_decode` (CUDA Graphs), power-of-2 bucketed compaction, persistent `_q_weight_buf` + `refresh_quantized_weights(model)`.
- **Known DLVM env gotchas** (save yourself time!):
  - Always `pip uninstall -y torchaudio` (DLVM `torchaudio` ABI conflicts with `transformers`).
  - Pin `transformers==4.51.3` (avoids `transformers 5.x` `KeyError: 'rope_type'`).
  - Install `python3.10-dev` if using `torch.compile` / Triton Inductor.
  - Set `WANDB_MODE=disabled WANDB_DISABLED=true`.

---

## 4. Next Steps: Stage 1 Sync RL & Stage 2 Async Lag (LOCKED RULES)
1. **2-min A100 Rollout Gate**: Before launching Stage 1 RL, verify `compile_decode` + `refresh_quantized_weights` gives `max_diff == 0.0` and measure tok/s speedup on A100.
2. **Stage 1 Sync GRPO (LOCKED USER CONSTRAINTS)**:
   - **`bs = 64`, `G = 8` (LOCKED)**: Never reduce `G` below 8 (prevents all-zero advantage groups on B3–B4). If `bs=64` is noisy, lower LR to `0.5×–0.7×` uniformly for both BF16 and NVFP4.
   - **Step floor**: `20M / 50M` must run **`600–800` steps** (at least 500+) so $\log_{10} C_{\text{RL}}$ spans $\ge 1.0$ decade after the 50-step transient. Eval **B3–B4 (554 puzzles)** every **50 steps**.
   - **Anchor $C_{\text{ref}}$**: Set $C_{\text{ref}}$ to the **empirical midpoint** of our actual RL runs' overlapping FLOPs range (NOT Pavel's $10^{20}$ FLOPs).
   - **5M RL**: Optional — only if `5M@11B` shows clear B3–B4 signal in a 200-step probe; otherwise rely on `10M` (`L_pt = 0.589–0.689`) for full Sigmoid ceiling $A_\infty$.
   - Fit **Fig. 2** ($f(L_{\text{pt}})$, $g(N, T)$, 10M Sigmoid $A_\infty$) and **Fig. 3** (Sync Iso-GPU-hours frontier & optimal $\rho_{\text{RL}}$).
3. **Stage 2 Async Lag + Mismatch (`+TIS`) + Compute Island Phase Diagram** (**Fig. 4 & Fig. 5**) using `50M@9.2B` (`nvfp4` vs `bf16`) as the anchor pair (`lag ∈ {0, 2, 4, 8, 16, 32, 64}`), plus B1–B5 Section 4.1 mechanism breakdown.
