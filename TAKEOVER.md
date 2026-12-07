# Agent Takeover Guide — E2E Low-Precision × Async Lag RL (`e2e-nvfp4-at-scale`)

**Updated:** 2026-12-07 03:39 UTC  
**Repo:** `/home/underfrog/pre2post-chess` → GitHub: `https://github.com/mom-3/e2e-nvfp4-at-scale`  
**Full Experiment Plan:** `/home/underfrog/pre2post-chess/EXPERIMENT-PLAN.md`  
**Previous Director Conversation:** `34d68428-7c01-411a-a62c-e1864df9f790`

---

## 1. Your Role & Hard Rules
- **You are the Director**: Monitor the final stretch of the Long-CoT GRPO 1,484-puzzle evals via a **1-hour `schedule` watchdog cron** (`0 * * * *`, `MaxIterations: 12`), intervene immediately on any VM preemption/OOM/stall, and execute tonight's post-eval analysis, plotting, and GitHub push.
- **GCP Auth & Projects**:
  - **Active Sweep Projects** (on `CentralBillingAccount` `billingAccounts/010FDB-394312-A5AB98`, 100% covered by `Other savings` credit, `$0.00` subtotal):
    - `memorylayers` (primary) and `memory-layers` (fallback).
    - Always pass `--account=tpu-runner@memory-layers.iam.gserviceaccount.com` and **OMIT `--service-account`**.
  - **Newly Activated Columbia Education Coupon Projects** (for **future** Phase 2 Iso-Compute / ablations, using `--account=hz3045@columbia.edu`, currently **0 VMs running**):
    - Coupon #1 (`01C1C8-E53244-6D5BDE`, `columbia.edu`): linked to **`jz-rl-h100-4`** (OLD project revived with **`GPUS_ALL_REGIONS=1`**, `us-central1` **`PREEMPTIBLE_NVIDIA_A100_80GB_GPUS=2`** ready now!) and **`e2e-nvfp4-edu`** (quota request submitted by user).
    - Coupon #2 (`01CEBF-AD2E72-1F4EC7`, `columbia.edu`): linked to **`jz-hpml`** (OLD project revived with **`GPUS_ALL_REGIONS=1`**, `us-central1` **`PREEMPTIBLE_NVIDIA_A100_80GB_GPUS=2`** ready now!) and **`e2e-nvfp4-edu-2`** (quota requests submitted for `us-central1` Spot A100 × 4, Spot H100 × 4, `GPUS-ALL-REGIONS` × 4; pending approval).
  - Use **`/snap/bin/gcloud`** (with `BypassSandbox: true` for network/tmux commands).
  - **NEVER touch** `claude-dev`, `mihir-jump-ew4`, or `vm3-learner`. Only manage `neon-*` VMs.
  - **Compute choice**: Spot A100 40GB (`a2-highgpu-1g`) or Spot A100 80GB (`a2-ultragpu-1g`) for GPU jobs. NEVER use Flex-start TPUs.
- **Industry-Standard Code Only**: `BF16` (`W16A16`), `FP8 E4M3` (`W8A8`, `128×128` weight / `1×128` act), `NVFP4` (`W4A4`, `block-16` + E4M3 block scale + FP32 outer scale), FP32 master weights, AdamW, fixed BF16/FP32 backward.

---

## 2. Local Uncommitted Code Optimization (Verified Bit-Exact!)
We wrote and deployed a **bit-exact fused Triton activation quantizer + 7→4 sibling-projection deduplication** (currently uncommitted in `/home/underfrog/pre2post-chess`):
- `llm_tokens/chess/triton_quant.py` (new): single-kernel Triton `e4m3` & `nvfp4` activation quantizer using `tl.div_rn`, `libdevice.rint`, `libdevice.log2/exp2`, and `inv_scalar` to match ATen `quantize_eager` with **`bit_exact=True, max_diff=0.0`** on all shapes.
- `llm_tokens/chess/projection_precision.py` (edited): wires in `quantize_activation_triton` + caches quantized activation across sibling projections sharing the same input (`q/k/v` and `gate/up`: 7 → 4 quantizations/layer).
- **Measured A100 Speedup**: `e4m3` **8.75×–10.46×** faster kernel (`564 μs → 54–64 μs`), `nvfp4` **12.25×–12.73×** faster kernel (`690 μs → 54–57 μs`), **1.7×–1.9×** faster end-to-end GRPO (~55–56 updates/hr, matching BF16).
- **TODO**: Commit these two files cleanly to `origin/main` along with the final Long-CoT reports & figures.

---

## 3. Exact Live State (as of 2026-12-07 03:39 UTC)
- **Phase A (87-Shard Long-CoT Corpus)**: **100% COMPLETE & ARCHIVED** (`34,283` examples, median thought `472` tokens, mean `521.5`, P90 `601.0`; `shared-cot-long.tar` gen `1796555962415470`; all 6 CPU VMs deleted). See `cot-long-report.md`.
- **Phase B (3-Precision Long-CoT SFT)**: **100% COMPLETE & ARCHIVED** (`bf16`, `e4m3`, `nvfp4` `sft-long.tar` verified with `47,245,312` finite FP32 params each; all 3 SFT A100 VMs deleted). `quant:codex-monitor` finished (`Goal achieved`).
- **Phase C (Long-CoT GRPO `grpo-long-160`, 25 arms + 3 step-0 baselines)**:
  - **Training**: **25/25 arms 100% COMPLETE (`160/160`)**!
  - **Full 1,484-Puzzle Evals (`grpo-long-sweep.md`)**: **21/25 arms + 1/3 baselines verified**; **7/9 Spot A100 VMs already deleted**!
  - **Only 2 VMs still `RUNNING`** in `memorylayers/us-central1-a` (supervised by `quant:codex-chess`):
    1. `neon-grpo-long-e4m3`: 6/7 lags verified (`0, 2, 4, 16, 32, 64`), only `lag=8` + `e4m3` step-0 baseline remaining (~25–35 min).
    2. `neon-grpo-long-nvfp4`: 4/7 lags verified (`0, 16, 32, 64`), only `lag=2, 4, 8` + `nvfp4` step-0 baseline remaining (~1–1.5h).
  - **Verified 1,484-Puzzle Results So Far (Overall Pass@1 / Pass@8)**:
    - **`bf16` (100% COMPLETE, VM deleted)**: SFT baseline `14.97% / 44.47%`; `lag 0`: `19.68%`, `lag 2`: `19.87%`, `lag 4`: `19.88%`, `lag 8`: `19.92%`, `lag 16`: `19.18%`, `lag 32`: `17.87%`, `lag 64`: `17.98%` (+4.7%–5.0% RL gain over SFT; -1.70% drop at `lag=64`).
    - **`e4m3` (6/7)**: `lag 0`: `19.02%`, `lag 2`: `19.68%`, `lag 4`: `19.81%`, `lag 16`: `18.89%`, `lag 32`: `18.53%`, `lag 64`: `17.01%` (-2.01% drop at `lag=64`).
    - **`nvfp4` (E2E, 4/7)**: `lag 0`: `16.81% / 39.76%`, `lag 16`: `14.26% / 38.88%`, `lag 32`: `12.48% / 38.07%`, `lag 64`: `12.51% / 38.81%` (-4.30% drop at `lag=64`, zero collapse!).
    - **`rollout-nvfp4` (100% COMPLETE, VM deleted)**: `lag 0`: **`0.20% / 1.28%`**, `lag 4`: **`0.99% / 5.26%`**, `lag 16`: `13.83% / 36.73%`, `lag 64`: `15.34% / 40.84%` (catastrophic train-inference mismatch collapse at low lag, with CoT length exploding `353 → 918 tokens`, delayed at high lag because rollout weights update more slowly!).
  - **CoT Length Growth (`lag=0`, step 1–5 → step 156–160)**:
    - `bf16`: `365.6 → 455.4 tok (+89.8)`
    - `e4m3`: `381.0 → 408.1 tok (+27.1)`
    - `nvfp4` (E2E): `352.2 → 422.6 tok (+70.4)`
    - `rollout-nvfp4`: `353.0 → 917.6 tok (+564.6, degenerate length explosion!)`

---

## 4. Tonight's Exact Plan (Your Immediate & Overnight Checklist)
1. **Immediately schedule a 1-hour recurring watchdog cron** (`CronExpression: "0 * * * *"`, `MaxIterations: 12`) to monitor `memorylayers` / `memory-layers` VMs, `grpo-long-sweep.md`, and `tmux capture-pane -t quant:codex-chess`.
2. **Finish Phase C (`grpo-long-160`) cleanly**:
   - Watch `neon-grpo-long-e4m3` and `neon-grpo-long-nvfp4` until all **25/25 arms + 3/3 step-0 baselines** are verified in `gs://memorylayers/neon-chess-h100-50m/20261204/grpo-long-160/` and **0 `neon-*` VMs remain** in `memorylayers` (delete any idle VM if `codex-chess` misses it).
3. **Plot, Commit, and Push Iso-Step Results**:
   - Run `scripts/chess_grpo/plot_results.py` pointing at `grpo-long-160` to generate all Long-CoT figures.
   - Commit `llm_tokens/chess/triton_quant.py`, `llm_tokens/chess/projection_precision.py`, updated `cot-long-report.md`, `grpo-long-sweep.md`, `TAKEOVER.md`, and the new `grpo-long-160` figures, and push to `origin/main`.
4. **Scientific Analysis (Ready for User Morning Review)**:
   - Compute normalized relative RL gain `Δ(lag) / Δ(0)` for `bf16`, `e4m3`, `nvfp4` using each precision's verified `step=0` SFT baseline.
   - Check `nvfp4` training curves at `lag=32, 64` (step 120 → 160 slope) to diagnose whether the steeper `-4.30%` drop at `lag=64` is slower convergence (recoverable with more steps) vs permanent `c > 0` interaction loss.
5. **Do NOT auto-launch Phase 2 Iso-Compute without confirming** (or prepare the exact launch plan for when the user wakes up):
   - Next planned experiment (discussed with user): **Iso-Compute / Iso-GPU-Hours** — extend `nvfp4` (and `e4m3`) on `lag=0, 16, 64` to `320–480` steps (mapping to native B200/H100 throughput `2.5×` / `1.6×` BF16) using the newly activated Columbia Education projects (`jz-rl-h100-4` / `jz-hpml`, or `e2e-nvfp4-edu*` once 4× GPU quota approves), plus optional `rollout-nvfp4 + TIS` at `lag=0`.
6. Once Phase C is archived, plotted, pushed, and all VMs are deleted, cancel the watchdog cron and leave a crisp morning summary for the user.
