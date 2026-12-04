# E2E Low-Precision × Async Lag RL Experiment Plan

## Research Question
Under an **end-to-end low-precision lifecycle** (`Pretrain → SFT → RL` in the same forward precision, with `FP32` master weights, `BF16/FP32` backward, and `AdamW` held fixed), how do **forward precision** (`BF16`, `FP8 E4M3`, `NVFP4`) and **RL async lag** ($S$) interact to determine:
1. The **stability boundary** and failure mechanisms;
2. The **Iso-GPU-Hours Pareto frontier** (synergy vs. trade-off);
3. **Hardware–algorithm co-design** trade-offs (native low-precision compute vs. high-bandwidth sync interconnect).

## Stage 1: Matched 50M E2E Pretrain + SFT (H100 80GB)
- **Model**: Qwen3 50M (`47.243M` tied params, 12 × 512, Chess LAN vocab).
- **Pretrain**: 1.75B tokens (`26,702` updates, matched seed=42 and ordered shards from `pavelslab-nyu/pretrain_v1_54B`) for each of:
  - `E2E BF16`
  - `E2E FP8 (E4M3)`
  - `E2E NVFP4`
- **SFT**: Shared decontaminated Stockfish-16 CoT trace corpus (87 shards, benchmark-excluded by ID/game/position), 3 epochs, context 3,072.
- All checkpoints archived to GCS.

## Stage 2: RL Async Lag Sweep (Spot TPU v6e-4)
- **Grid**: 3 E2E precisions (`BF16`, `FP8 E4M3`, `NVFP4`) × 6 async lags ($S \in \{0, 2, 4, 8, 16, 32\}$) = **18 core runs** (seed=42, plus extra seeds on boundary points).
- **Zero-cost diagnostics logged per step**:
  - Overall `Pass@1` / `Pass@8` + **B1–B5 difficulty-tier breakdown**
  - Rollout-to-learner **KL** and **Effective Sample Size (ESS)**
  - Single-step **weight & logit drift rate**
  - Collapse step $t_{\text{collapse}}$ (if any)

## Stage 3: Regression & Compute-Optimal Modeling
1. **Interaction regression**:
   $$R(p, S) = R_0 - c_q \cdot \delta_q(p) - c_s \cdot S^\gamma - c_{\text{int}} \cdot \delta_q(p) \cdot S$$
   Tests whether quantization and async lag are orthogonal ($c_{\text{int}} \approx 0$) or compound ($c_{\text{int}} > 0$), plus **Data Collapse** check across `(KL/ESS) vs. Pass@1`.
2. **Hardware-calibrated Iso-GPU-Hours**:
   $$\text{Cost}(p, S) = \frac{C_{\text{pre}}^{\text{BF16}}}{\alpha_{\text{pre}}(p)} + \frac{C_{\text{sft}}^{\text{BF16}}}{\alpha_{\text{pre}}(p)} + \frac{C_{\text{rl}}^{\text{BF16}}}{\alpha_{\text{rl}}(p) \cdot \beta_{\text{async}}(S)}$$
   Anchored to published Blackwell/H100 speedups (NVIDIA NeMo RL / Thinking Machines) to solve for compute-optimal `(Precision*, Lag*)` and derive hardware co-design recommendations.
