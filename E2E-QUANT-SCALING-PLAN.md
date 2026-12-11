# Project Plan: End-to-End Low-Precision Scaling Laws (Pretraining to Async RL)

**Project Codename:** `E2E-Quant-Pre2Post` (`e2e-nvfp4-at-scale`)  
**Updated:** 2026-12-07  
**Base Testbed:** `pavelslab-nyu/pre2post-chess` (arXiv:2607.16097) + our bit-exact Triton quantizer (`llm_tokens/chess/triton_quant.py`)

---

## 1. Core Research Questions

1. **RQ1 (Pretraining Chinchilla Penalty & Hardware Frontier):**  
   What is the effective parameter/compute penalty of E2E 4-bit pretraining $L_{\text{4bit}}(N, T)$ relative to BF16 across $N \in \{5\text{M}, 10\text{M}, 20\text{M}, 50\text{M}\}$? Under realistic Blackwell (GB300) roofline throughput (`4.5 bits/val` NVFP4, `8.25 bits/val` MXFP8), when does 4-bit win in Iso GPU-hours?
2. **RQ2 (Pretrain-to-RL Interface & Slope vs. Ceiling Penalty):**  
   Using the local log-linear anchor method $R_{N,T}(C) = R^{\text{ref}}_{N,T} + B_{N,T}(\log_{10} C - \log_{10} C_{\text{ref}})$ on B3–B4 (554 puzzles):
   - Does E2E 4-bit fall on the same $f(L_{\text{pt}}) \approx R^{\text{ref}}_{N,T}$ curve as BF16, or incur an extra RL precision penalty?
   - Is 4-bit RL degradation a **Slope Penalty** (slower convergence $B_{N,T}$, recoverable with more steps / faster rollout) or a **Ceiling Penalty** (permanently lower $A_\infty$, directly measurable on saturated 10M/20M Sigmoid runs)?
3. **RQ3 (Async RL Lag & Compute Island Break-Even):**  
   In bandwidth-constrained Compute Island RL where 4-bit reduces weight-sync traffic by $3.56\times$ (`4.5` vs `16 bits/val`) and lowers async lag $\text{Lag}_4(B) \approx \frac{1}{3.56}\text{Lag}_{16}(B)$, what is the exact bandwidth threshold $B^*$ below which **E2E 4-bit (small lag)** beats **BF16 (large lag)** at Iso GPU-hours? And why is **E2E 4-bit** required over **BF16-train + 4-bit-rollout** (train-inference mismatch collapse, with and without TIS)?

---

## 2. Frozen Infrastructure & Precision Spec

- **Pretraining Corpus:** Pinned `pavelslab-nyu/pretrain_v1_54B` (vocab 81, LAN).
- **SFT Corpus:** Pinned 87-shard Long-CoT Stockfish depth-20 corpus (`34,283` examples, `shared-cot-long.tar`, 3 epochs, LR `3e-4`, ctx `3,072`).
- **RL Training Corpus:** Full Pavel `rl_dataset_easy_skewed.csv` converted to `rl-train-pavel-full.parquet` (**`62,288` puzzles**, strictly excluding all 1,484 benchmark IDs/FENs, `max_prompt_length=512`, `data.filter_overlong_prompts=True`).
- **RL Algorithm:** `verl` GRPO (`G=8`, `temp=1.0`, `lr=1e-5`, `kl_loss_coef=0.001`, `low_var_kl`, `clip_ratio=0.2`, `train_batch_size=64` = 512 rollouts/step, `CUDATurnRollout` for bit-exact rollout/learner alignment).
- **Primary Scaling Eval:** B3–B4 (`554` puzzles, non-saturated intermediate difficulty) every 50–100 RL steps; full B1–B5 (`1,484` puzzles) at final checkpoints.
- **Model Sizes (from arXiv:2607.16097 Table 2):**
  - Pretraining Chinchilla: `5M, 10M, 20M, 50M` (clean ~2× geometric ladder; `32M` reserved only as optional out-of-sample blind check).
  - Stage 1 Sync RL: `10M, 20M, 50M` (3 sizes for valid $\log_{10} N$ fit + 10M/20M full Sigmoid saturation).
  - Stage 2 Async Lag: `50M` (full lag sweep) + `20M` (2-point scale verification).
- **Precision Recipe:**
  - **Master weights & AdamW:** FP32.
  - **Main E2E 4-bit recipe:** Forward **NVFP4 (`W4A4`, block-16 + E4M3 scale + FP32 outer)** + Backward **BF16** (cleanly isolates 4-bit forward; zero backward bug risk; 100% captures rollout bandwidth, Compute Island 3.56× weight-sync compression, and train-inference alignment).
  - **Single-Point Backward Bridge Ablation (20M/50M):** `F4+B8 (MXFP8+SR)` vs `F4+B4 (NVFP4+SR)` vs `F4+B16` (already implemented & unit-tested in `projection_precision.py`) to verify parity and justify MXFP8 backward speed in Phase 3's GB300 roofline.
  - **Mismatch Control:** `BF16-train + NVFP4-rollout` (already proven to collapse to `0.20%` at `lag=0` on 50M; add `+TIS` control in Phase 2).

---

## 3. Four-Phase Execution Plan

### Phase 0: Backward Precision Implementation & 20M 3-Way Ablation (Day 1)
1. Extend `llm_tokens/chess/projection_precision.py` to support configurable `backward_precision`:
   - `fp32` (legacy), `bf16`, `mxfp8_sr` (block-32 E5M2/E4M3 with unbiased stochastic rounding for `dX` and `dW`), `nvfp4_sr` (block-16 NVFP4 with stochastic rounding).
2. Add unit tests verifying unbiasedness of stochastic rounding, finite gradients, and bit-exact forward parity.
3. Run 20M 3-way ablation (short pretrain + SFT + 300-step GRPO on `pavel62k`, `bs=64`): `F4+B16` vs `F4+B8 (MXFP8+SR)` vs `F4+B4 (NVFP4+SR)` to freeze the main E2E recipe.

### Phase 1: WSD Pretraining + Sync RL Scaling Law (`Lag = 0`)
- **WSD Pretraining:** For each of `5M, 10M, 20M, 32M, 50M`, run 1 WSD (Warmup-Stable-Decay) mainline per precision (`bf16`, `e2e-4bit`), forking 4–5 log-spaced token checkpoints with short linear cooldowns so $L_{\text{pt}}$ ranges overlap cleanly between BF16 and 4-bit.
- **SFT + Sync GRPO (`10M, 20M, 50M`):**
  - Run fixed 3-epoch Long-CoT SFT on each forked checkpoint.
  - Run sync GRPO (`bs=64`, `pavel62k`, 300–500 steps for 50M; up to saturation for 10M/20M), evaluating B3–B4 every 50 steps.
  - Fit Stage 1 per-run $(R^{\text{ref}}_{N,T}, B_{N,T})$ around unified $C_{\text{ref}}$ + Stage 2 $f_p(L_{\text{pt}})$ and $g_p(N, T)$ + 10M/20M Sigmoid ceilings $A_\infty$.

### Phase 2: Async Lag Sweep & Mismatch / TIS Ablation
- **50M Anchor Pair** (matched $L_{\text{pt}}$ or matched pretrain GPU-hours):
  - Group A (`BF16`), Group B (`E2E 4-bit`): `lag ∈ {0, 2, 4, 8, 16, 32, 64}` (`bs=64`, `pavel62k`).
  - Group C (`BF16-train + NVFP4-rollout`): `lag ∈ {0, 4}` + **`+TIS` control at `lag=0`**.
  - Group D (`20M` scale check): `lag ∈ {0, 16}` for `BF16` & `E2E 4-bit`.
- **Zero-TIM Sanity Check:** Verify $\rho \equiv 1.0$ / `rollout_corr/kl_k3 ≈ 0` at `lag=0` (guaranteed by shared `CUDATurnRollout` + bit-exact `triton_quant.py`).
- **Interaction & Bias Diagnostics (Honest Empirical Reporting):**
  - Compute $\text{Interaction}(\text{Lag}) = (R_{\text{BF16},0} - R_{p,\text{Lag}}) - [(R_{\text{BF16},0} - R_{p,0}) + (R_{\text{BF16},0} - R_{\text{BF16},\text{Lag}})]$ (`< 0` Sub-additive, `≈ 0` Additive, `> 0` Super-additive). Note: 50M pilot (`grpo-long-160`) observed `e4m3 ≈ +0.31 pp` (Additive) and `nvfp4 ≈ +2.60 pp` (Super-additive).
  - Separate **Variance (Slope Penalty)** vs. **Bias (Ceiling Penalty)** via `10M/20M` Sigmoid asymptotes $A_\infty$ and Pavel Section 4.1 **Tail Discovery vs. Wrong-Mode Amplification** breakdown.
  - **Optional Mitigation (Phase 2.5):** If E2E NVFP4 remains super-additive due to clip bias + tail suppression, test whether asymmetric/wider clipping (e.g. `clip_ratio_high=0.28`), mild entropy regularization, or TIS reduces `Interaction(Lag)` toward Additive / Sub-additive.

### Phase 3: Compute Island System Model & 5 Core Figures
- Calibrate roofline using published Blackwell GB300 specs (`4.5 bits/val` NVFP4, `8.25 bits/val` MXFP8, `16 bits/val` BF16).
- Solve GPU-hour constrained frontier and plot:
  - **Fig. 1:** Pretraining Chinchilla $L(N, T)$ (IsoFLOP + Iso GPU-hours).
  - **Fig. 2:** Joint RL Scaling Law $f(L_{\text{pt}})$ and $g(N, T)$ (BF16 vs E2E 4-bit) + 10M/20M Sigmoid $A_\infty$.
  - **Fig. 3:** Sync Iso GPU-hours frontier & optimal RL compute share $\rho_{\text{RL}}$.
  - **Fig. 4:** Async Lag degradation, derived step break-even ratio $R^*$, and Mismatch (`+TIS`) ablation.
  - **Fig. 5:** Compute Island Phase Diagram (Inter-island Bandwidth $B$ vs. GPU-hours).
