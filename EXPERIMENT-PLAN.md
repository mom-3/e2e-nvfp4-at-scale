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
2. **Decoupled 3-Layer Evaluation Axes (Zero Confounding)**:
   - **Layer 1 (Hardware-Agnostic Algorithm Axis)**: X-axis = Async Lag $S$ and RL Updates $t$ (pure empirical `Pass@1/Pass@8`, `KL k3`, `ESS`, `Logit Drift`, and interaction $c_{\text{int}}$; zero hardware assumptions).
   - **Layer 2 (Fixed-GPU Compute Speedup Axis)**: Fix 1 specific Blackwell GPU (B200 / RTX PRO 6000 Blackwell, NVLink / no sync bottleneck) and plot `Pass@1 vs. Effective RL GPU-Hours` using measured or published $\alpha_{\text{rl}}(p)$ (isolating native FP4/FP8 compute speedup only).
   - **Layer 3 (Fixed-GPU, Varying-Interconnect Axis — Compute Islands)**: Fix GPU + target model scale (e.g., 671B MoE) and plot `Pass@1 vs. Interconnect Bandwidth B` (10 Gbps WAN → 400 Gbps IB → NVLink) via $S(p, B) = \lceil \text{ModelBytes}(p) / (B \cdot t_{\text{step}}(p)) \rceil$ (isolating interconnect substitution only).

## Practical Implications & Hardware–Algorithm Co-Design Thesis
1. **Same-Datacenter Long-Tail RL (Straggler Hiding)**: Even on NVLink clusters, long CoT / agentic tool-use creates 50–80% sync bubbles. E2E low-precision enables stacking FP4 compute speedups with high async lag ($S=8\text{–}32$) safely.
2. **Compute Islands (Geo-Distributed / Neocloud RL)**: Tolerates physical distance and 25 Gbps WAN links, while E2E NVFP4 cuts weight-sync payload by $4\times$ (shrinking effective lag $S$ by $4\times$).
3. **Core Co-Design Thesis — Compute + Async Substitutes for Interconnect**: *"Native FP4 compute + asynchronous RL can significantly substitute for expensive high-bandwidth synchronous interconnects."*
   - **Control Experiment**: Compare `E2E NVFP4` vs. `Rollout-Only BF16→NVFP4` (reusing `BF16` SFT) to test whether E2E training is necessary for high-lag stability.
   - **Bandwidth Substitution Curve**: Map `(Precision, Lag)` to induced interconnect bandwidth $B$ via $S(p, B) = \lceil \text{ModelBytes}(p) / (B \cdot t_{\text{step}}(p)) \rceil$ and plot `Pass@1 vs. Interconnect Bandwidth B` to quantify the exact bandwidth savings.

## Follow-Up Extensions (After 50M 3×7 Matrix Completes)
1. **Rollout-Only Control**: `Rollout-Only BF16→NVFP4` (reusing `BF16` SFT, `lag ∈ {0, 4, 16, 64}`) to prove E2E NVFP4 is necessary for high-lag stability.
2. **Precision-Aware Scaling Law (Iso-GPU-Hours)**: Add a matched-budget **`100M E2E NVFP4`** point (following Pavel's scaling ladder) to compare `50M BF16` vs. `50M NVFP4 (more RL steps)` vs. `100M NVFP4 (larger model)` at identical GPU-hours.
3. **LR Sensitivity Check**: Small ablation at $\sqrt{B}$-scaled LR (`2e-6 / 3e-6` vs. `1e-5`) on `lag ∈ {0, 16, 32}`.
