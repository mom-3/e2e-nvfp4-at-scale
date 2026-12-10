# E2E-Quant-Pre2Post (`pre2post-chess`): Complete Empirical Record & Observations

**Date:** 2026-12-10  
**Repository:** `https://github.com/mom-3/e2e-nvfp4-at-scale`  
**W&B Project:** `https://wandb.ai/johnzhang2366-columbia-university/e2e-nvfp4`  
**Reference Paper:** Shen, Li, Rahman, Sun, Goldblum, Telgarsky & Izmailov, *Understanding Reasoning from Pretraining to Post-Training* (`arXiv:2607.16097`)

> **Purpose of this document:** This is an exhaustive, claim-free working dossier of every completed experimental stage, exact datapoint, system/numerics audit, and empirical observation from our project so far. It is intended as a shared factual context for discussing next steps, forming hypotheses, and designing decisive follow-up experiments.

---

## 1. Project Setup & Experimental Matrix

- **Base Testbed:** Chess puzzle reasoning (`pavelslab-nyu/pre2post-chess`), Qwen3 architectures (`5M, 10M, 20M, 50M`), vocabulary size `81` (pretraining) → `85` (SFT/RL, LAN notation).
- **Pretraining Corpus:** `pavelslab-nyu/pretrain_v1_54B` (54B tokens).
- **SFT Corpus:** 87-shard Long-CoT Stockfish depth-20 dataset (`shared-cot-long.tar`; 33,762 training examples, 33,473 passing trainer preparation; 3 epochs = **69,173,304** nonpadding input tokens, 1,572 updates at effective batch 64, `lr=3e-4`, `ctx=3072`).
- **RL Training Corpus:** Full Pavel `pavel62k` (`62,288` puzzles, `62,205` after prompt-length filtering, strictly excluding all 1,484 benchmark puzzles).
- **RL Algorithm (`verl` GRPO):** `bs=16` prompts × `G=8` rollouts (`128` trajectories/step), `temp=1.0`, `lr=1e-5`, `kl_loss_coef=0.001` (`low_var_kl`), `clip_ratio=0.2`, 1 PPO epoch, `max_prompt_length=512`, `max_response_length=1024`, eager HF rollout (no static cache / no compile decode / no compaction).
- **Precision Recipes:**
  - **BF16:** Standard BF16 forward & backward with FP32 AdamW master weights (`pavelslab-nyu/Chess-Pretrain-Models` parents).
  - **E2E NVFP4 (`W4A4` forward):** Forward NVFP4 (`W4A4`, block-16 + E4M3 block scales + FP32 per-tensor outer scale via deterministic Triton/PyTorch quantizer in `llm_tokens/chess/triton_quant.py` & `projection_precision.py`), FP32 AdamW master weights. Pretraining passed BF16 backward explicitly; SFT/RL local workers defaulted to FP32 surrogate backward.
  - **Mismatch Control (Group C):** BF16 learner + NVFP4 rollout (`50m_mismatch_lag0`, `50m_mismatch_lag4`).
- **Evaluation Benchmarks:**
  - **Online periodic eval (every 50 steps):** 1 sampled rollout per puzzle on filtered B3–B4 (`267 B3 + 287 B4 = 554` puzzles).
  - **Terminal full eval (`eval_full_benchmark.py`):** 8 sampled rollouts per puzzle (`seed=42`) on all 1,484 puzzles (`B1=310, B2=299, B3=267, B4=288, B5=320`; `B3–B4 = 555`).

---

## 2. Stage 0 / Phase 1: Pretraining & Annealing (17 NVFP4 + 27 Pavel BF16)

### 2.1 Clean Common-Holdout Re-Evaluation (`raw.45997.npy` + `raw.45998.npy`)
An independent audit (`audit3_apples_and_stage2.md`) discovered that the original Fig. 1 compared BF16 evaluated on `raw.10733.npy` against NVFP4 evaluated on `raw.45997.npy` + `raw.45998.npy`, and that `raw.10733.npy` was present in the NVFP4 training pool (`shared-pretrain-10k.tar`) and loaded during `20M` NVFP4 training. On matched 5M controls, `raw.10733.npy` is `+0.002335 nats` (BF16) / `+0.002556 nats` (NVFP4) higher than `45997/45998`.

We therefore re-evaluated **all 27 BF16 + all 17 linear-anneal NVFP4 checkpoints** on the exact same A100-SXM4-40GB (`torch 2.9.1+cu129`, `transformers 4.51.3`, all 1,122 blocks / 18 batches per shard) on `raw.45997.npy` + `raw.45998.npy` (explicitly held out from NVFP4 training) (`results/audit3/common_fit_45997_45998.json`):

| Family | Fit Type | Floor $E$ | $\alpha$ (Params) | $\beta$ (Tokens) | RMSE (nats) | $R^2$ | $N_{\text{eff}}/N$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **BF16 (27 ckpts)** | Free $E$ | `0.000` | `0.0979` | `0.5976` | `0.0105` | `0.9826` | — |
| **BF16 (27 ckpts)** | Fixed $E$ | `0.412` | `0.4657` | `0.5761` | `0.0140` | `0.9689` | — |
| **E2E NVFP4 (17 ckpts)** | Free $E$ | `0.000` | `0.1118` | `0.8730` | `0.0044` | `0.9931` | — |
| **E2E NVFP4 (17 ckpts)** | Fixed $E$ | `0.412` | `0.3935` | `1.0677` | `0.0083` | `0.9752` | — |
| **Pooled (27 + 17)** | Shared $(\alpha,\beta)$, Fixed $E$ | `0.412` | `0.4570` | `0.6515` | `0.0125` | — | **`0.7790`** |

- **Key Observations:**
  - On the clean common holdout (`45997/45998`), the pooled shared-exponent effective parameter ratio is **$N_{\text{eff}}/N = 0.7790$** (superseding the earlier uncalibrated `0.645` estimate).
  - Actual post-anneal token exposures differed slightly from nominal labels: high-budget NVFP4 checkpoints saw `8.672B` (`10M/9.2B`), `12.014B` (`20M/11B`), and `10.120B` (`50M/9.2B`) tokens, vs. Pavel BF16 model cards `9.158B`, `10.568B`, and `9.182B`.

---

## 3. Stage 1A: Long-CoT SFT (18/18 Checkpoints) & Export Config Audit

All 18 SFT runs (9 BF16 + 9 NVFP4 across `10M, 20M, 50M` × 3 pretraining token budgets) completed 3 epochs (`1,572` updates, `69.17M` nonpadding tokens).

- **Step-0 SFT Performance:** High-budget `50M@9.2B` NVFP4 SFT started at **`7.22%`** B3–B4 (40/554) vs. BF16 **`6.86%`** (38/554). Across smaller sizes (`10M/20M`), NVFP4 SFT also started at or above BF16 on the 1-draw online evaluator.
- **Important Provenance / Config Findings (`audit3_apples_and_stage2.md`):**
  1. **`rope_theta` Drift in 20M/50M NVFP4:** All 9 BF16 and 3 `10M NVFP4` checkpoints retained `rope_theta = 1,000,000` across pretraining, SFT, and RL. The 6 `20M/50M NVFP4` pretraining exports saved `1,000,000` inside `rope_parameters.rope_theta` (Transformers 5.20.2 format), which `transformers==4.51.3` ignored during SFT/RL, falling back to top-level **`rope_theta = 10,000`** with YaRN (`inv_freq[32] = 0.004400` vs. `0.0003333`).
  2. **Embedding Tying:** All 9 BF16 models tie `embed_tokens` and `lm_head` (shared parameter & gradient buffer); all 9 NVFP4 models have untied embeddings/head (`+32.6K` params at 10M, `+43.5K` at 20M/50M).

---

## 4. Stage 1B: Synchronous GRPO (`lag=0`, 18/18 Runs)

### 4.1 Complete 18-Run Datapoint Table

| SFT Parent | PT Loss | RL Steps | Init B3–B4@1 | Final B3–B4@1 | Final B3–B4@8 | Final Overall@1 | Final Overall@8 | Mean Train Reward | Mean `kl_k3` (nat/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10m_0.92B_bf16` | 0.6959 | 1000 | 0.00% | 0.81% | 1.98% | 1.47% | 3.84% | 0.0163 | `0.000083` |
| `10m_0.92B_nvfp4` | 0.6890 | 1000 | 0.72% | 1.60% | 6.31% | 4.09% | 13.21% | 0.0489 | `0.02166` |
| `10m_2.7B_bf16` | 0.6214 | 1000 | 0.36% | 3.06% | 10.99% | 7.70% | 20.82% | 0.0795 | `0.000119` |
| `10m_2.76B_nvfp4` | 0.6167 | 1000 | 1.08% | 1.96% | 8.11% | 4.75% | 15.97% | 0.0739 | `0.02911` |
| `10m_9.2B_bf16` | 0.5765 | 1000 | 1.44% | 4.78% | 17.84% | 10.94% | 28.37% | 0.1444 | `0.000141` |
| `10m_9.2B_nvfp4` | 0.5885 | 1000 | 2.17% | 2.10% | 9.19% | 4.85% | 15.97% | 0.0744 | `0.03350` |
| `20m_1.6B_bf16` | 0.6297 | 800 | 1.26% | 2.70% | 9.19% | 8.10% | 22.04% | 0.0858 | `0.000095` |
| `20m_1.1B_nvfp4` | 0.6443 | 800 | 2.35% | 2.07% | 8.29% | 5.12% | 16.31% | 0.0768 | `0.01718` |
| `20m_2.6B_bf16` | 0.5995 | 800 | 1.26% | 4.44% | 16.04% | 10.23% | 27.09% | 0.1369 | `0.000087` |
| `20m_3.3B_nvfp4` | 0.5854 | 800 | 2.17% | 2.73% | 9.37% | 5.51% | 16.85% | 0.0801 | `0.02352` |
| `20m_11B_bf16` | 0.5512 | 800 | 0.54% | 5.61% | 19.82% | 12.43% | 30.86% | 0.1497 | `0.000123` |
| `20m_11B_nvfp4` | 0.5571 | 800 | 1.44% | 2.21% | 7.75% | 4.49% | 15.16% | 0.0685 | `0.02654` |
| `50m_0.69B_bf16` | 0.6452 | 600 | 1.99% | 4.05% | 15.14% | 9.59% | 26.68% | 0.1485 | `0.000058` |
| `50m_0.92B_nvfp4` | 0.6040 | 600 | 4.33% | 4.48% | 16.58% | 11.26% | 29.92% | 0.1787 | `0.01112` |
| `50m_2.3B_bf16` | 0.5566 | 600 | 4.87% | 8.94% | 27.39% | 18.55% | 40.03% | 0.2593 | `0.000064` |
| `50m_2.76B_nvfp4` | 0.5374 | 600 | 6.68% | 7.70% | 26.31% | 16.80% | 38.68% | 0.2559 | `0.01271` |
| `50m_9.2B_bf16` | 0.5093 | 600 | 6.86% | **14.01%** | **37.48%** | **25.51%** | **47.98%** | 0.3682 | `0.000073` |
| `50m_9.2B_nvfp4` | 0.5087 | 600 | 7.22% | **9.48%** | **30.81%** | **19.66%** | **43.19%** | 0.3027 | `0.01576` |

### 4.2 Key Stage 1 Empirical Observations (`pavel_repro_audit.md` & `nvfp4_deep_forensics_report.md`)
1. **Finite-Budget RL Gap vs. Asymptotic Ceiling:**
   - At `50M@9.2B`, BF16 finishes `+4.53 pp` ahead on B3–B4 (`14.01%` vs. `9.48%`, 95% puzzle-level Wald interval `[+1.04, +8.02] pp`) and `+5.85 pp` ahead overall (`25.51%` vs. `19.66%`).
   - However, **asymptotic Sigmoid ceilings (`A_inf`) are not well-identified** on these 10M/20M runs (6 of 12 profile likelihood intervals extend to 100%).
   - **50M NVFP4 is not universally capped below BF16:** At step 100, `50M@9.2B` NVFP4 briefly matched BF16 online (`11.91%` vs. `11.73%`) before declining to `9.75%` by step 600. It also outperforms `20M@11B` BF16 (`5.61%`) and `50M@2.3B` BF16 (`8.94%`). In an earlier 160-step GRPO recipe, NVFP4 gained `+3.36 pp` vs. `+1.51 pp` for BF16.
2. **Negative Within-Run Slopes in Fig. 2(b):**
   - All 9 BF16 runs have positive OLS learning slopes; 5 of 9 NVFP4 runs have negative OLS slopes (e.g., `10M@9.2B` NVFP4 drops from 17/554 at step 50 to 9/554 at step 1000, slope `-1.48 pp/dec`).
   - Across-run token slope coefficients are `+1.02 [-0.22, +2.26]` (BF16) vs. `-0.92 [-2.13, +0.30]` (NVFP4) — both 95% CIs include zero, and restricting to the common absolute FLOP window weakens the NVFP4 trend to `-0.17`.
3. **First-Move Legality Degradation in NVFP4:**
   - On online validation from step 0 to the final 3 evals, legal parsed first-move rate **dropped by >25 pp** in `10M@9.2B` NVFP4 (`79.78% → 52.35%`) and `20M@11B` NVFP4 (`77.44% → 51.44%`), and dropped `88.63% → 80.32%` in `50M@9.2B` NVFP4. Over the same horizon, BF16 rose (`20M`: `31.77% → 79.30%`; `50M`: `87.91% → 89.29%`).
4. **Pavel Paper Reproduction (`figures/pavel_repro/`):**
   - All 26 numbered figures in `arXiv:2607.16097` were inventoried; 25 SVG/PNG figure pairs were reproduced from local data (`scripts/pavel_repro/reproduce.py`). Figures requiring per-state legal-move probability vectors (Fig. 5, 20, 25) or parsed CoT search trees (Fig. 21–24) require post-hoc trajectory/logit logging.

---

## 5. Deep Systems & Weight Forensics (Why Sync W4A4 Diverges from BF16)

### 5.1 Root Cause of the `253×–294×` Higher `kl_k3` at `lag=0` (`kl_kernel_root_cause.md`)
- **Observation:** Even before the first optimizer step (`lag=0`, shared weights, shared quantizer), NVFP4 exhibits `kl_k3 = 0.0111–0.0336 nats/token` (median `0.0220`) vs. BF16 `0.000058–0.000141` (median `0.000087`) — a **253×** ratio. Summed across ~500-token trajectories, the mean accumulated log-probability discrepancy is **`16.81 / 14.02 / 7.75 nats/trajectory`** (`10M/20M/50M` NVFP4) vs. **`0.063 / 0.050 / 0.033`** (BF16).
- **Root Cause Isolation:**
  - The Triton NVFP4 kernel (`triton_quant.py`) is **clean and deterministic** (per-row scaling, zero batch coupling, zero atomics, zero bit differences on fixed rows).
  - The first divergence occurs inside **Layer-0 SDPA**: cached single-query decode (rollout) vs. full-sequence forward (learner) have different physical K/V reduction shapes, producing 1-ULP BF16 differences in only **0.30%** of Layer-0 SDPA outputs (`rel L2 = 0.00036`).
  - Under **W4A4** (4-bit E2M1 activation rounding), a 1-ULP perturbation crossing a rounding midpoint (e.g., `1.25 → 1.2578`) jumps from `1.0 → 1.5` (**64× amplification**), snowballing across 12 layers into `0.03453 nats` output KL.
- **Causal Controls on Frozen `50M@9.2B` NVFP4 SFT (96 positions):**

| Intervention on Identical Frozen 50M Weights | Cached vs. Full Exact KL (nats) |
|---|---:|
| Native `W4A4` (NVFP4 weights + NVFP4 activations) | **0.03453** |
| Match physical K/V width (mask added suffix) | **0.000628** (`-98.2%`) |
| **`W4A16` (NVFP4 weights + BF16 activations)** | **0.0001195** (`-289×`) |
| Identical single-query prefix shape on both paths (diagnostic only, impractical) | **0.000000** |

  - Switching only activations to NVFP4 on a **frozen 10M BF16 SFT** reproduces the exact same jump (`0.000118 → 0.07870 nats`), proving this is an activation-quantization mechanism independent of NVFP4 weights, RoPE, or embedding tying.
- **Impact on GRPO Updates (Fixed 50M Rewarded Batch):** Replacing the detached behavior denominator with a unit-ratio control showed that the `lag=0` mismatch triggered **`7.94%`** active PPO clipping in NVFP4 (vs. `0.09%` in BF16), dropping gradient cosine to **`0.426`** (BF16 `0.989`) and AdamW update cosine to **`0.380`** (BF16 `0.921`).

### 5.2 Direct Checkpoint Weight Forensics (`nvfp4_deep_forensics_report.md`)
Using recovered live `50M` lag-2 production learners (`NVFP4 step 350/400` vs. `BF16 step 550/600`, containing FP32 master weights, AdamW moments, and 3 consecutive policy versions):
- **Not Grid-Trapped — Sparse Flips Amplified `108.5×`:**
  - Over 50 updates, FP32 master projection displacement was nearly identical (`0.42954` NVFP4 vs. `0.43012` BF16, within `0.14%`), yet **decoded forward-weight displacement was `11.3×` larger** (`8.8944` vs. `0.7865`; cosine with master step `0.0548` vs. `0.5467`).
  - On a single step (`NV350`), only **`0.01831%`** of signed FP4 codes flipped, yet the decoded weight update norm was **`108.50×`** the FP32 master step norm (BF16: `9.29×`), with cosine `0.01055` (BF16: `0.1077`), while retaining `1.195×` projection along the Adam descent direction.
  - **No Rank Collapse:** Median normalized effective rank of decoded `ΔW` grew from `0.112` (1 step) to **`0.889`** (cumulatively over 350 steps).
- **Activation Precision Amplifies Real Weight Steps `311×`:** Holding the exact same production weights and full-sequence scorer fixed over 2 updates (`348→350`), full-vocab KL was **`0.11005`** under native W4A4 activations vs. **`0.000354`** under BF16 activations (**`311×` reduction**, observed on 16/16 puzzles; `157×` at `398→400`).

---

## 6. Stage 2: Async Policy Lag (`16/16` Complete, `lag ∈ {0, 2, 4, 8, 16, 32, 64}`)

All 16 Stage 2 runs completed with `10,503` raw records strictly satisfying `behavior_version = max(0, learner_version - lag)` (`audit3_apples_and_stage2.md`).

### 6.1 Complete Stage 2 Datapoint Table (50M Sweep + Mismatch + 20M Scale Check)

| Arm | Lag | B3–B4@1 | B3–B4@8 | Overall@1 | Overall@8 | Mean `k3` | Token ESS/N | Active Clip % | Interaction(Lag) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `50m_bf16` *(S1)* | 0 | **14.01%** | 37.48% | 25.51% | 47.98% | `.000073` | 99.99% | 0.000% | `0` |
| `50m_bf16` | 2 | 13.15% | 36.40% | 25.91% | 47.98% | `.000108` | 99.98% | 0.0003% | — |
| `50m_bf16` | 4 | 13.56% | 36.94% | 25.61% | 48.05% | `.000170` | 99.97% | 0.002% | — |
| `50m_bf16` | 8 | 12.97% | 35.86% | 25.38% | 46.97% | `.000332` | 99.92% | 0.046% | — |
| `50m_bf16` | 16 | **9.86%** | 30.63% | 19.51% | 41.24% | `.003332` | 98.88% | 0.558% | — |
| `50m_bf16` | 32 | 10.16% | 33.15% | 19.33% | 43.46% | `.011265` | 95.36% | 1.905% | — |
| `50m_bf16` | 64 | 10.14% | 34.23% | 20.56% | 45.49% | `.005540` | 98.12% | 1.208% | — |
| `50m_nvfp4` *(S1)* | 0 | **9.48%** | **30.81%** | 19.66% | 43.19% | `.01576` | 95.58% | 3.305% | `0` |
| `50m_nvfp4` | 2 | 9.28% | 29.91% | 19.74% | 42.99% | `.01606` | 95.36% | 3.444% | `-0.65 pp` |
| `50m_nvfp4` | 4 | 9.84% | 31.89% | 19.79% | 44.61% | `.01629` | 94.92% | 3.520% | `-0.81 pp` |
| `50m_nvfp4` | 8 | 9.84% | 34.59% | 20.49% | 44.74% | `.01625` | 95.25% | 3.729% | `-1.40 pp` |
| `50m_nvfp4` | 16 | **10.02%** | 33.33% | **21.02%** | 45.69% | `.01714` | 94.76% | 3.994% | **`-4.69 pp`** |
| `50m_nvfp4` | 32 | 9.37% | **36.94%** | 19.16% | 46.77% | `.02115` | 93.40% | 4.693% | **`-3.74 pp`** |
| `50m_nvfp4` | 64 | **10.32%** | **39.46%** | 19.31% | **49.53%** | `.01977` | 93.98% | 4.641% | **`-4.71 pp`** |
| `50m_mismatch` | 0 | **0.11%** | 0.72% | 0.27% | — | `.459` | — | — | Collapse |
| `50m_mismatch` | 4 | **0.05%** | 0.36% | 0.06% | — | `.383` | — | — | Collapse |
| `20m_bf16` | 0 → 16 | 5.61% → 4.03% | 19.82% → 14.95% | 12.43% → 7.89% | — | — | — | — | `-1.58 pp` |
| `20m_nvfp4` | 0 → 16 | 2.21% → 1.71% | 7.75% → 7.57% | 4.49% → 4.84% | — | — | — | — | `-0.50 pp` |

### 6.2 Key Stage 2 Observations (`stage2_subadditive_forensics.md` & `stage2_coverage_mechanism.md`)
1. **Strong Sub-Additive Interaction (`-4.69 pp` at `lag=16`, `-4.71 pp` at `lag=64`):**
   - BF16 hits a sharp cliff between `lag=8` and `lag=16` (`12.97% → 9.86%` B3–B4; trajectory summed `k3` jumps `10×` from `0.118 → 1.299 nats`; final-100 training reward drops `39.69% → 33.98%`; first-move legality drops `90.19% → 79.24%`).
   - NVFP4 already starts at `7.726 nats` summed trajectory `k3` at `lag=0` (going to `8.214` at `lag=16`), so increasing lag adds relatively little marginal shock. NVFP4 stays flat (`9.28–10.32%`) and matches BF16 at `lag=16` and `lag=64` (head-to-head leads of 7 and 8 draws out of 4,440; statistically tied on one seed).
2. **Group C Mismatch Collapse:** BF16-train + NVFP4-rollout collapses immediately (`k3 ≈ 0.46`, `97.8–99.3%` zero-advantage groups, `0.05–0.11%` B3–B4). Note: a separate `+TIS` control at `lag=0` has not yet been run.
3. **Coverage (`pass@8`) vs. Repeat-Success Tradeoff Under High Lag:**
   - From `lag=0 → 64`, NVFP4 B3–B4 `pass@8` rises from **`30.81%`** (171/555 puzzles) to **`39.46%`** (219/555 puzzles, `+48` puzzles; overall B1–B5 coverage rises `641 → 735` across all 5 tiers), while mean wins per covered B3–B4 puzzle drop **`2.46 → 2.09`**.
   - Symmetric decomposition of `pass@1` (`0 → 64`): **`+2.46 pp`** from broader coverage vs. **`-1.63 pp`** from lower repeat success (`+0.83 pp` net). BF16 shows a similar `pass@8` rebound from `lag=16 → 64` (`30.63% → 34.23%`, wins/covered puzzle `2.58 → 2.37`).
   - **Training Signal Mechanism:** In the final 100 updates, `lag=64` vs. `lag=0` reduces `8/8` all-win groups (`94 → 29`, which get zero GRPO advantage) and `0/8` all-fail groups (`597 → 488`), increasing mixed groups (`909 → 1,083 / 1,600`) and yielding **+435 more positive-advantage solutions** (`3,602` vs. `3,167`) despite `-85` fewer total wins. At equal total wins (`39.07/128`), `lag=64` covers `11.28` vs. `9.94` prompts/16 (BF16: `11.33` vs. `9.99`).
   - **Timing:** On training prompts, frozen SFT (`updates 1–65`) covered `66.44%`, late `lag=0` dropped to `62.69%` (sharpening collapse), and late `lag=64` rose to `69.50%`. The sustained `lag=64` coverage advantage emerges **after update 200** (`+7.09 pp` in updates 401–600; `+7.27 pp` when aligned by sampler version), ruling out a pure 64-step delay.
   - **Asymmetric Clipping Signal:** On 50-step aged NVFP4 continuations, ordinary PPO clipping hit `6.85%` of positive vs. `6.82%` of negative eligible tokens, but removed **`11.08%`** of positive-advantage gradient mass vs. **`4.35%`** of negative-advantage mass.

---

## 7. Hardware Roofline & Compute Island Modeling (`gb300_roofline.py`)

- **Grounded NVIDIA GB300 NVL72 Per-GPU Dense Specs:** `2,500` TFLOP/s BF16, `5,000` TFLOP/s FP8, `15,000` TFLOP/s FP4, `8.0 TB/s` HBM.
- **Weight-Sync Compression (Actual 50M RL Layouts):** `94.61 MB` (BF16) vs. `49.07 MB` (MXFP8) vs. `26.95 MB` (NVFP4, including FP32 residuals & 84 outer scales) → **`3.510×`** compression.
- **Ideal Learner GEMM Speedup on GB300:** `F4+B16 = 1.385×`, `F4+B8-SR = 2.571×`, `F4+B4-SR = 6.000×` (note: current RL workers used FP32 backward surrogate; decode at batch 1 is `2.765×` faster for NVFP4, dropping to `1.04×` at batch 128 where KV-cache traffic dominates).
- **Phase Diagram (`Fig. 5`):** Under equal-step terminal 50M curves, there is no universal finite bandwidth crossing $B^*$ over the measured lag domain (smallest BF16 lead is `0.023 pp` at 35 Gbps). Under iso-GPU-hour modeling (`scripts/stage2_lag/gb300_roofline.py`), NVFP4 winning bandwidth intervals depend on budget and transport policy (e.g., at `0.028` RL GPU-hours: `0.168–0.495 Gbps` fixed-delay or `0.262–0.699 Gbps` latest-only).

---

## 8. Open Questions & High-Leverage Next Experiments

1. **The Decisive `W4A16` vs. `W4A4` vs. `BF16` Controlled Experiment (Highest Priority):**
   - Fix `rope_theta = 1,000,000` on a fresh `50M NVFP4 SFT` (eliminating the RoPE confound).
   - Run matched 50M GRPO at `lag ∈ {0, 8, 16, 64}` comparing **`BF16`**, **`W4A16` (NVFP4 weights + BF16 activations)**, and **`W4A4` (E2E NVFP4)**, keeping all other hyperparameters identical.
   - *What it tests:* Does removing the 250×–311× W4A4 activation-rounding TIM via `W4A16` recover BF16-level `lag=0` RL performance while preserving `3.51×` weight-sync compression? And does `W4A16` then show a BF16-like lag cliff or retain NVFP4's sub-additivity?
2. **Matched `n=8` Held-Out SFT Baseline:** Run `eval_full_benchmark.py` (`n=8`) on the archived `50M@9.2B` BF16 & NVFP4 SFT checkpoints to establish whether `lag=64` (`39.46%` B3–B4 `pass@8`) is net discovery above SFT or avoided sharpening collapse.
3. **Separate Warmup vs. Continued Lag & Signed Clipping:** Branch `lag=0` vs. `lag=64` after a 65-step SFT warmup, and log per-sign clipped gradient mass.
4. **Mismatch `+TIS` Control:** Run `50m_mismatch_lag0` with Truncated Importance Sampling (`+TIS`) to complete the planned Group C ablation.
5. **Pavel Sec. 4.1 Mechanism Logging:** Save per-state legal-move probability distributions and CoT traces on matched SFT → RL endpoints to directly plot Tail Discovery vs. Sharpening (Paper Fig. 5 & Fig. 25).

---

## 9. Key Repo Reports & Artifacts Index
- **Pretrain / Fig. 1 Clean Holdout:** `results/audit3/common_fit_45997_45998.json`, `results/audit3/bf16-common.jsonl`, `results/audit3/nvfp4-common.jsonl`
- **Pavel 26-Figure Audit & Reproduction:** `pavel_repro_audit.md`, `scripts/pavel_repro/reproduce.py`, `figures/pavel_repro/`
- **W4A4 `kl_k3` Root Cause:** `kl_kernel_root_cause.md`, `scripts/kl_root_cause/minimal.py`
- **Deep Weight & Signal Forensics:** `nvfp4_deep_forensics_report.md`, `scripts/forensics/`, `results/forensics/`
- **Stage 2 Async Lag & Sub-Additivity:** `results/stage2_async_lag_summary.json`, `figures/fig4_async_lag.svg`, `figures/fig5_compute_island.svg`, `stage2_subadditive_forensics.md`, `stage2_coverage_mechanism.md`
- **Apples-to-Apples & GB300 Roofline Audit:** `audit3_apples_and_stage2.md`, `scripts/stage2_lag/gb300_roofline.py`
