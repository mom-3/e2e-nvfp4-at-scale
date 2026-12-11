> For current priorities and run status, see the [Quant4 handoff](QUANT4.md). This document is a historical snapshot.

# Agent Takeover Guide — E2E Low-Precision Scaling Laws (`e2e-nvfp4-at-scale`)

**Updated:** 2026-12-08 18:53 UTC  
**Repo:** `/home/underfrog/pre2post-chess` → GitHub: `https://github.com/mom-3/e2e-nvfp4-at-scale` (HEAD: `46ede40`, pushed to `origin/main`)  
**Master Research Plan:** `/home/underfrog/pre2post-chess/E2E-QUANT-SCALING-PLAN.md`  
**Previous Director Conversation:** `0e2e5f25-c600-47d6-8ead-59cf995324af`

---

## 1. Your Immediate #1 Goal (Before Anything Else!)
Put on your **High-Perf ML Systems hat** and **scrutinize the shit out of GPU utilization, MFU, kernel fusion, Triton quantization, memory bandwidth, and training/rollout throughput** on our running pretraining VMs (`neon-wsd-20m-nvfp4`, `neon-wsd-50m-nvfp4`) and our codebase (`llm_tokens/chess/projection_precision.py`, `llm_tokens/chess/triton_quant.py`, `pretraining/training/trainer_hf.py`, `rl/verl/workers/rollout/hf_rollout.py`)!
- **Hard constraint**: Every optimization MUST remain **mathematically / bit-exact equivalent** (`max_diff=0.0` for quantization; identical effective batch `524,288` tokens/step for pretrain).
- **Known high-value leads to scrutinize & benchmark**:
  1. `50M NVFP4` pretraining on A100 40GB is currently at `114k tok/s` (`MFU = 10.4%`, `31.4 / 40 GB` VRAM, `bs=64, accum=8`). Why only 10.4% MFU?
  2. **Training-time sibling activation deduplication (`7 → 4` quantizes/layer)**: `act_cache` in `projection_precision.py` currently only runs during inference (`not torch.is_grad_enabled()`), NOT during training (`q/k/v` and `gate/up` still quantize the same input 3× and 2×!).
  3. **Partial `torch.compile`**: Mark `Projection.apply` with `@torch.compiler.disable` (or register as custom op) so Inductor fuses Qwen3 RMSNorm + RoPE + SwiGLU + residual adds without fighting Triton.
  4. **Dataloader shard loading**: Every worker (`num_workers=4`) currently logs `[dataset] Loading shard: raw.XXXX.npy` 4× at shard boundaries; check if CPU/IO or redundant shard caching is stalling GPU.
  5. **Triton weight quantizer / fused backward**: Check if `quantize(weight, mode, weight=True)` or `Projection.backward` (`bf16` matmul + `.float()` cast) has unnecessary copies/casts, and whether `torch.compile` or CUDA graphs can accelerate `CUDATurnRollout` for Stage 1 RL!
- **Also**: Re-schedule a **1-hour watchdog cron (`0 * * * *`, `MaxIterations: 24`)** to monitor the 2 running WSD Pretraining VMs (`neon-wsd-20m-nvfp4`, `neon-wsd-50m-nvfp4`), restart if Spot-preempted, and delete once `final.tar` is verified in GCS.

---

## 2. GCP Auth, Projects & Hard Rules
- **Primary Active Project**: `memorylayers` (on `CentralBillingAccount`, `$0.00` subtotal, 100% credit covered).
  - Always pass `--account=tpu-runner@memory-layers.iam.gserviceaccount.com` and **OMIT `--service-account`**.
  - SSH works via `--internal-ip` (e.g., `/snap/bin/gcloud compute ssh <vm> --project=memorylayers --zone=us-central1-c --internal-ip --account=tpu-runner@memory-layers.iam.gserviceaccount.com`).
  - **NEVER touch** `claude-dev`, `mihir-jump-ew4`, `vm3-learner`, or `vm4-qwen4-gen`. Only manage `neon-*` VMs.
- **Columbia Education Projects** (`--account=hz3045@columbia.edu`):
  - `jz-rl-h100-4` (Cloud NAT `nat-router`/`nat-config` configured in `us-central1`) and `jz-hpml` both currently report **billing disabled** (coupons exhausted/suspended); `e2e-nvfp4-edu` / `e2e-nvfp4-edu-2` have `GPUS_ALL_REGIONS=0` pending. Use `memorylayers` Spot A100 (`a2-highgpu-1g`) until user re-enables billing.
- Use `/snap/bin/gcloud` with `BypassSandbox: true` for network/GCP commands.

---

## 3. Exact Live State & Where Everything Is Stored (as of 2026-12-08 18:53 UTC)

### A. Completed & Archived Work
1. **50M Long-CoT GRPO Pilot (`grpo-long-160`) — 100% COMPLETE & PUSHED (`904adec`)**:
   - **25/25 arms + 3/3 step-0 SFT baselines** (`1,484` puzzles each) in `gs://memorylayers/neon-chess-h100-50m/20261204/grpo-long-160/`, local cache `/tmp/grpo-long-160-cache/`, report `grpo-long-sweep.md`, figures in `figures/grpo-long-160/`.
   - **Key findings**:
     - SFT-0: `bf16` `14.97%`, `e4m3` `15.03%`, `nvfp4` `9.70%`.
     - `rollout-nvfp4` (Mismatch): collapses to **`0.20%`** at `lag=0`, `0.99%` at `lag=4` (CoT explodes `353 → 918 tok`).
     - E2E `nvfp4`: **`16.81%`** at `lag=0` (`+7.11 pp` RL gain), `17.08%` at `lag=2`, `12.51%` at `lag=64`.
     - Interaction term `Interaction(64)`: `e4m3 = +0.31 pp ≈ 0` (Additive); `nvfp4 = +2.60 pp > 0` (Super-additive, `c_abs = -0.464 pp / log2(1+lag)`).
2. **Full Pavel RL Dataset (62,288 puzzles)**:
   - Converted from `pavelslab-nyu/chess_puzzle_training_datasets` `rl/rl_dataset_easy_skewed.csv` (strictly excluding all 1,484 benchmark IDs/FENs, `max_prompt_length=512`, `filter_overlong_prompts=True`).
   - Local: `/tmp/rl16k/rl-train-pavel-full.parquet` and bundle `/tmp/rl16k/stage2-long-6532415-helper-pavel62k-v2.tgz`.
   - GCS: `gs://memorylayers/neon-chess-h100-50m/20261204/grpo-long-480-pavel62k/input/stage2-long-6532415-helper-pavel62k-v2.tgz`.
3. **Phase 0 Stack Equivalence Check — PASSED**:
   - `neon-wsd-10m-bf16-check` (`10M BF16 @ 0.92B`, cosine, `524,288` tok/step, `tie_word_embeddings=False`): **`val_loss = 0.6850`** vs. Pavel HF `pavelslab-nyu/Chess-Pretrain-Models/model_10m_0.92B` **`val_loss = 0.7056`** on exact same `raw.10733.npy` shard.
   - **Result**: We legally reuse Pavel's entire BF16 HF suite (`pavelslab-nyu/Chess-Pretrain-Models` & `Chess-SFT-Models`) as our BF16 baseline!
4. **Codebase Upgrades Already Committed & Pushed (`46ede40`)**:
   - `llm_tokens/chess/triton_quant.py`: bit-exact single-kernel Triton `e4m3` & `nvfp4` activation quantizer (`12.5×` faster).
   - `llm_tokens/chess/projection_precision.py`: configurable `backward_mode` (`fp32`, `bf16`, `mxfp8_sr`, `nvfp4_sr` — all unit-tested) + `grad_accum` weight-quantization cache keyed by `weight._version`.
   - `pretraining/training/optim_sched.py`: `wsd` (Warmup-Stable-Decay) scheduler.
   - `pretraining/training/trainer_hf.py`: `backward_precision` + configurable `tie_word_embeddings=False`.

### B. Active Phase 1 WSD Pretraining (`gs://memorylayers/neon-chess-h100-50m/20261208/wsd-pretrain/`)
All NVFP4 runs use **Forward NVFP4 + Backward BF16**, FP32 master weights, `524,288` tok/step, `tie_word_embeddings=False`, `fused AdamW`, `wsd` stable mainline (`lr=1e-3`, saving every 1,000 steps), 1-to-1 aligned with Pavel's HF token checkpoints:
- **`neon-wsd-10m-bf16-check`** (`10M BF16 @ 0.92B`): **100% COMPLETE**, `final.tar` (665 MB) in GCS, VM deleted (`val_loss = 0.6850`).
- **`neon-wsd-5m-nvfp4`** (`5M NVFP4 @ 11B`): **100% COMPLETE**, `final.tar` (227 MB) in GCS, VM deleted.
- **`neon-wsd-10m-nvfp4`** (`10M NVFP4 @ 9.2B`): **100% COMPLETE**, `final.tar` (570 MB) in GCS, VM deleted (`val_loss = 0.6078`).
- **`neon-wsd-20m-nvfp4`** (`20M NVFP4 @ 11B`): **`RUNNING`** in `memorylayers/us-central1-c` (`10.128.15.193`, Spot A100, launched `17:57 UTC`, startup script `/tmp/startup-wsd-pretrain.sh`).
- **`neon-wsd-50m-nvfp4`** (`50M NVFP4 @ 9.2B`): **`RUNNING`** in `memorylayers/us-central1-c` (`10.128.0.49`, Spot A100, ~25% done at `step 3,690, loss=0.5672, 114k tok/s`).

---

## 4. Next Steps After GPU/MFU Scrutiny
1. Implement any mathematically equivalent speedups you discover (and verify bit-exact parity + measured speedup on A100).
2. Monitor `neon-wsd-20m-nvfp4` and `neon-wsd-50m-nvfp4` via 1-hour watchdog until `final.tar` is archived and both VMs are deleted.
3. Run **10% linear WSD annealing (`1e-3 → 1e-4`)** from the Pavel-aligned fork checkpoints (`5M`: 3, `10M`: 4, `20M`: 5, `50M`: 5) → fit **Fig. 1 (Chinchilla $L_{\text{4bit}}(N, T)$ vs BF16)**.
4. Select **9 representative checkpoints** (`10M/20M/50M` × 3 each) → fixed 3-epoch Long-CoT SFT (`shared-cot-long.tar`) → Stage 1 Sync GRPO (`bs=64`, `pavel62k`) + B3–B4 anchor scaling law ($f(L_{\text{pt}}), g(N, T)$, 10M/20M Sigmoid $A_\infty$) → Stage 2 Async Lag + Compute Island Phase Diagram.
