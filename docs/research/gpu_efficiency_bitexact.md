# Single-A100 W4A4 rollout and terminal-eval efficiency

## Isolated A100 acceptance

On a single A100-SXM4-40GB, the final opt-in configuration passed the rollout, full training-state, terminal-outcome and process-memory gates below. The control used pristine commit `912f054`. Both runs loaded the same clean 50M SFT, native SDPA, seed 42, BF16 backward, 16×8 training and 32×8 evaluation. Training used deterministic PyTorch algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8` on both sides. Terminal evaluation used standard eager inference on the **same saved eight-step learner**, SHA-256 `8ea419959c4a29d661ae59c10f3e2e76f984beccaed804759794ebb1dfa7436c`. [Run receipt, measured pairs and source hashes](../../results/perf_bitexact_a100/acceptance.json) · [Per-phase hashes, per-puzzle outcomes and driver records](../../results/perf_bitexact_a100/evidence.tar.gz)

| Measured workload | Pristine | Candidate | Change |
|---|---:|---:|---:|
| GRPO seconds/step, mean of steps 2–7 | 44.206 | 42.010 | 4.97% less time |
| Terminal seconds/batch, mean of all 48 | 63.231 | 44.429 | 29.74% less time |
| Terminal process time, minutes including setup | 50.89 | 35.84 | 15.05 min saved |
| Driver peak during real GRPO, GiB | 37.910 | 12.021 | |
| Driver peak during terminal eval, GiB | 39.230 | 18.713 | |
| Maximum across all acceptance phases, GiB | 39.230 | **18.713** | strict limit 25 |

**What matched.** On four focused prompts/batches, all 187,085 raw logit values and corresponding post-transform scores, generated IDs, stop lengths, chosen log-probs and sampler RNG states matched. The cases covered the real 256×656 first-turn prefill, a 134-draw forced cache growth, ordinary train sampling and a singleton. The eight real updates matched across all 32 segments, per-step diagnostics, FP32 master weights, AdamW, scheduler, and rollout and validation RNG. Terminal eval matched all **11,872 ordered binary outcomes on 1,484 puzzles**, all 236 segment traces and their RNG states. The candidate was faster on 6/6 warm training pairs and 48/48 terminal pairs. Individual pairs and the host tracing cost are in the receipt. The trainer skipped online validation in the eight-step measurement. A separate train–validation–train replay checked the score-free return. These timings describe one paired canary on one checkpoint and seed.

**Why the deterministic training control was necessary.** Under stock settings, the first five rollout segments agreed and the first update changed the weights. Two pristine replays of precisely the same learner inputs disagreed on 125/135 pre-clip gradients (norms 0.0809050873 and 0.0809068307). Five isolated replays of the actual last-layer attention backward produced 2 distinct dQ hashes with identical operands. dK, dV and the isolated embedding gradients each produced one. Deterministic backward reduced dQ to one hash and all 135 gradients and AdamW states matched in the fixed-batch A/B. Stock full-run timings after trajectories diverged cannot measure a speedup at equal work. [Fixed-update replay](../../scripts/chess_grpo/perf_bitexact/fixed_update.py) · [Isolated backward replay](../../scripts/chess_grpo/perf_bitexact/kernel_replay.py)

**What met the memory limit.** A preliminary run with owned slabs, score-free return, simplified scales, quantized-only SwiGLU, paired RoPE and the direct mask still reached 39.266 GiB. Its training tensors peaked at 11.30 GiB allocated. The final run also used the one-launch K/V append, expandable segments and a 23 GiB native caching-allocator budget. The driver-reported process maximum includes CUDA overhead. The 23 GiB setting controls PyTorch allocation only. Timings and peaks above are for the complete configuration. The isolated tests verified 2,139,095,041 scale encodings, 21,296,352 BF16 quantizer outputs, 110,797,333 mask words, eight masked SDPA pairs, and 5,110,272 paired rotary output words.

Set the following in the **new** learner and evaluator processes before importing the chess modules. All code switches default off. Other attention treatments retain their existing cache and mask paths.

```bash
export CHESS_BITEXACT_KV=1 CHESS_BITEXACT_KV_COPY=1 CHESS_BITEXACT_EVAL_RETURN=1
export CHESS_BITEXACT_SWIGLU=1 CHESS_BITEXACT_E4M3=1
export CHESS_BITEXACT_MASK=1 CHESS_BITEXACT_ROPE=1
export CHESS_BITEXACT_ALLOCATOR_MIB=23552 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

[Harness](../../scripts/chess_grpo/perf_bitexact/run.sh) · [Cache and score-free sampling](../../rl/verl/workers/rollout/hf_rollout.py) · [Quantization](../../llm_tokens/chess/triton_quant.py) · [Mask](../../llm_tokens/chess/rollout_mask.py) · [Rotary](../../llm_tokens/chess/triton_rope.py)

## Pre-canary engineering analysis

**Test KV cache ownership first. Keep the existing HF sampler and attention calls.** On the largest first-turn terminal batch, the V cache keeps **7.688 GiB** of packed projection storage alive for **1.922 GiB** of values. Inside each turn, every subsequent decode step copies the entire growing K and V history. Both costs can be attacked while keeping every row, token position, sampling draw and attention extent. Carrying that same cache *across* an environment turn failed an exactness test.

### Baseline and budget

The reference is the deployed clean 50M bundle `051fa46`, Transformers 4.51.3, native eager CUDA rollout, training at 16 puzzles × 8 samples and terminal eval at 32 × 8, seed 42. Terminal eval disables score collection. The no-grad W4A4 projection path already caches decoded weights by version and packs QKV and gate/up. Each of 12 layers has four BF16 projection GEMMs on quantized operands and four activation-quantizing kernels, including the fused norms and SwiGLU. Counting seven fresh weight quantizations per layer per token would misidentify the bottleneck. [Rollout dispatch](../../rl/verl/workers/rollout/hf_rollout.py#L316) · [Projection dispatch](../../llm_tokens/chess/projection_precision.py#L385) · [Terminal evaluator](../../scripts/chess_grpo/eval_full_benchmark.py#L117)

| Local evidence | Result | Engineering implication |
|---|---:|---|
| Archived Stage 2 50M NVFP4, steady window | 41.089 s/step, 35.154 s generation (85.6%) | A 1.25× generation speedup would give about **34.06 s/step**, holding other work fixed. |
| Clean A05 native attention, first 19 logged updates | Median 36.657 s/step, 33.065 s generation, 1,274 useful policy tokens/generation-second | On step 1 the useful rate was 39,446 / 34.177 = **1,154/s**. The logged 1,732/s uses total tokens and whole-step time. |
| A05 archived GPU memory sample | **35,714 MiB**, 10,114 MiB above 25 GiB | A sampled footprint bounds peak memory from below. The sampled 97% peak GPU utilization gives neither sustained occupancy nor the allocation phase. |
| Terminal eval, all five tiers | 1,484 puzzles, 48 batches. Reported 55–60 min, or 68.8–75.0 s/batch on average | A 10% elapsed-time reduction is 5.5–6.0 minutes. A per-kernel timing breakdown is still missing. |

These estimates use archived logs and local checkpoint experiments. CPU parity, offline SM80 compilation and modeled bytes are identified below. End-to-end A100 speed and a whole-process peak below **25 GiB** remain open. [Steady-state window](audit3_bugs_and_rl_perf.md#L44) · [Clean train log](/tmp/m1m2-50m-audit/v2/A05-train.log) · [Archived GPU evidence](/tmp/m1m2-50m-audit/v2/launch-evidence-20261210T203906Z.json)

### 1. Fix V ownership, then remove repeated KV prefix copies

**Patch A.** The fused linear splits width 2,048 into Q/K/V widths 1,024/512/512. Rotary produces new K storage. V stays a view and HF stores the view on the first cache update in each layer. On real weights at four rows × 311 columns, a single V had **15,286,272 logical bytes** backed by **61,145,088 bytes**. For the real 256 × 656 batch that is **5.766 GiB of avoidable retained storage** across 12 layers. Peak savings depend on when attention, the MLP and the allocator release storage. [Packed QKV](../../llm_tokens/chess/projection_precision.py#L548) · [Pinned HF cache update](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/cache_utils.py#L404-L449)

```python
class OwningValues(DynamicCache):
    def update(self, k, v, layer_idx, cache_kwargs=None):
        first = layer_idx == len(self.key_cache)
        pair = super().update(k, v, layer_idx, cache_kwargs)
        if first and v.untyped_storage().nbytes() > v.nbytes:
            self.value_cache[layer_idx] = v.clone(memory_format=torch.contiguous_format)
        return pair  # First attention still receives the original layout.

# In _generate_hf, pass past_key_values=OwningValues() to each generate call.
```

The standalone patch passed **96** captured CPU SDPA calls on the clean checkpoint, including argument bytes and strides, **2,720** post-transform score values, sampled tokens, chosen log-probs and terminal RNG state. [Replay and prototype](/tmp/e2e-bitexact-kv/own_v_probe.py)

**Patch B.** Compare A with a dynamic cache that owns both K and V. Keep HF `generate`. Start each layer at `min(limit, W + 128)` columns, where `limit = W + max_new_tokens - 1` and W is that call’s physical prompt width. Grow in 128-column increments on demand, copying the valid prefix once per growth. Allocate and release old storage one layer at a time. Return only the written extent, maintain the HF per-layer logical lengths and layer-0 seen-token count, and discard the cache at the end of the segment. Reuse the existing append logic independently of the compacted generator. [Prefix storage](../../rl/verl/workers/rollout/hf_rollout.py#L253) · [Native generation entry](../../rl/verl/workers/rollout/hf_rollout.py#L377)

```python
# Inside update()
start = self.get_seq_length(layer_idx)
end = start + k.shape[-2]
# Grow this layer's backing pair if end exceeds capacity, copying [:start].
k_slots[..., start:end, :].copy_(k)
v_slots[..., start:end, :].copy_(v)
self.key_cache[layer_idx] = k_slots[..., :end, :]
self.value_cache[layer_idx] = v_slots[..., :end, :]
return self.key_cache[layer_idx], self.value_cache[layer_idx]
```

Raw K+V costs **24 KiB per row per column** across 12 layers. At B=256 and K=1,024, one original append moves about **12 GiB** in logical reads+writes. At W=656 the initial 784-column slab costs **4.594 GiB**, versus **9.838 GiB** for reserving the full first-turn budget. On the 48 real first-turn batch geometries, *if each made 256 draws*, native concatenation would move **75.222 TiB**. The 128-column growth design would move **0.657 TiB**, including prefill, appends and one growth copy. This models only raw cache maintenance. The 24 append copies per tick, upstream head expansion, SDPA reads and all projection work still execute. [Batch geometry](/tmp/e2e-bitexact-kv/geometry.json) · [Pinned HF head expansion and SDPA](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/integrations/sdpa_attention.py#L6-L62)

The slab prototype matched **264 SDPA calls and 135,745 score cells** across four CPU cases, including B=256 with heterogeneous stops, a singleton and a weight mutation. The B=256 test used cropped prompts. A separate forced-growth test matched another **96 SDPA calls**. The pinned attention path expands four KV heads to eight and calls `contiguous()` before SDPA. Verify actual device input layouts, alignment and backend on wide prompts and every attention treatment before enabling the change there. [Slab results](/tmp/e2e-bitexact-kv/kv_proof.json) · [Growth prototype](/tmp/e2e-bitexact-kv/kv_grow_probe.py)

**Keep the turn boundary.** On four real B1 positions, replaying the same generated tokens, forced `<call_env>` and actual opponent reply, incremental continuation changed **340/340 next-token logits** relative to the production fresh prefill. KL(fresh ‖ reused) was **0.03028, 0.00574, 0.01050, 0.12389 nats**. First-turn padding is also substantial (5,079,144 physical versus 2,246,480 useful token positions, **55.8%** padding). Preserve puzzle order, physical geometry and all eight sampling lanes for this comparison. Duplicating singleton logits for eight identical prompts changed **448/680** FP32 cells (max 3.81 × 10⁻⁶). The 4→32 and cropped 32→256 tests passed. Prompt deduplication is therefore shape-sensitive. [Turn replay](/tmp/e2e-bitexact-kv/turn_compare.json) · [Repeated-prompt test](/tmp/e2e-bitexact-kv/dedup.out)

**Score-free evaluation.** The evaluator already requests zero scores, yet the shared producer passes `return_dict_in_generate=True`, keeping the returned KV alive while computing lengths and copying responses to the host. Use `return_dict_in_generate=need_scores` and select `sequences = output.sequences if need_scores else output`. On four full B1 prompts at W=311 and eight draws, the old return object held **29.8125 MiB** of KV. Changing only the return container reproduced every model-head output, sequence and final RNG byte on CPU. This shortens the live interval after generation. Its effect on the peak and on elapsed time requires measurement. [Evaluator adapter](../../scripts/chess_grpo/eval_full_benchmark.py#L39) · [Return site](../../rl/verl/workers/rollout/hf_rollout.py#L385) · [Replay](/tmp/chess-bitexact-051fa46/eval_return.py)

### 2. Remove prefill temporaries and per-token launches

Apply each change separately. The first two rows reduce memory pressure during long prefills. The last three target repeated work during decode. Counts below are operation or traffic estimates unless explicitly measured.

| Priority and edit | Quantified opportunity and exactness condition |
|---|---|
| **3 · Emit only the quantized SwiGLU output** in unhooked, no-grad CUDA W4A4. Add a single-output op and fake implementation. In the existing kernel guard only the raw `tl.store` with `EMIT_ACT: tl.constexpr`, then feed `F.linear(q_act, q_weight)`. | Preserve the BF16 rounding **before** quantization. Eliminates **4.5 / 9 MiB of writes per tick** at 128 / 256 rows. At B=256, W=656, one raw output allocation is **492 MiB**. Offline SM80 PTX went from 16 to 8 BF16 global store instructions with matching arithmetic counts. Keep both outputs for backward and hooks. [Kernel](../../llm_tokens/chess/triton_quant.py#L195) · [Down projection](../../llm_tokens/chess/projection_precision.py#L509) · [PTX comparison](/tmp/n4_eff_proj/ptx.log) |
| **4 · Directly write the padded BF16 attention mask** for the native non-sliding CUDA SDPA path. Obtain left-pad counts from known row lengths. Launch one contiguous `[B,1,Q,K]` output. | For physical query column s, key k and pad count p, `allow = (s < p) or (p <= k <= s)`. Store BF16 words **0x8000** for allowed and **0xff7f** otherwise. This preserves negative zero and HF’s fully masked-row handling. Retain HF’s mask-free branch and generic fallback for other masks. Largest first mask **210.125 MiB**. CPU matched **313,179,678** words/strides using the CUDA unmask rule. Actual Triton interpreter matched **76,197** elements and the kernel compiled for SM80. [Pinned mask construction](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py#L604-L753) · [Kernel and test](/tmp/chess-bitexact-051fa46/mask_kernel.py) |
| **5 · Pair Q/K rotary operations** within each layer. Separately test gathering a model-specific YaRN table by the existing logical position IDs. | Two products rounded to BF16, then a BF16 addition. Preserve indexing, signs and actual output strides even for Q=1. Pairing can remove up to **108 eager kernel submissions/tick** across 12 layers. Five Triton-interpreter shape tests passed. Separately, the CPU scheduling oracle plus table matched all **144 layer calls**, full scores, tokens and RNG on a clean checkpoint trajectory. Build the 1 MiB BF16 cos/sin table from the loaded rotary module on-device. Invalidate on frequency, scaling, dtype or device changes, and fall back outside the table. [Projection call](../../llm_tokens/chess/projection_precision.py#L562) · [Kernel](/tmp/n4_eff_proj/paired_rope.py) · [Checkpoint replay](/tmp/n4_eff_proj/rope-deployed.log) |
| **6 · Simplify E4M3 rounding of nonnegative block scales** if quantization ranks high in the trace. Derive the power-of-two step from FP32 exponent bits. | For finite clamped magnitude, use biased step exponent `max((bits >> 23) - 3, 118)`. Preserve ties-to-even, `div_rn`, and saturation at 448. Compared **157,286,401 consecutive FP32 inputs** from 2⁻¹⁰ through 448 against the CPU arithmetic oracle with zero bit mismatches. Standalone SM80 PTX at 1,024 channels went from **806 to 528** instructions. Run old-versus-new Triton on the deployed stack, including ±0 at the full quantizer, subnormals and threshold neighbors. [Quantizer](../../llm_tokens/chess/triton_quant.py#L57) · [Exhaustive oracle](/tmp/n4_eff_proj/e4scale.py) |
| **7 · Fuse post-sample integer bookkeeping** only if host launch gaps persist. Replace HF PAD selection, EOS tests, per-lane live flag and all-done reduction by one integer kernel. | The pinned loop issued **13** tensor operations for this work in a CPU trace. Keep the same FP32 softmax and multinomial call for every original lane, including finished lanes, with the original stop and max-length semantics. CPU integer equivalence passed at batch sizes up to 256. Leave the final stop poll in place for the first A/B. [Stopping-state probe](/tmp/gpu-bitexact-rollout/fsm.py) |

If Q/K norm still owns the memory peak, reuse one private FP32 scratch tensor for square, the normalized product, and the final FP32 weight multiply, preserving the existing BF16 round between the last two. Keep the original reduction extent and the output hook. This removes one explicit FP32 Q temporary (**512 MiB at B=256, W=512**). All **288** norm outputs, strides and the sampled CPU trajectory matched. Check temporary allocations inside mixed-dtype operations on CUDA. [Prototype](/tmp/n4_eff_proj/qnorm.py)

### A100 acceptance before the next wave

1. **Locate the peak and the idle time.** On an isolated A100-40GB, pin the deployed bundle, weights, CUDA/PyTorch/Triton versions, math settings and seed. Add NVTX ranges for segment prefill/decode, scorer, learner and eval. Record B/Q/K, live rows, generated policy tokens, KV-copy bytes, actual GEMM/SDPA kernels, CUDA submission gaps and device time. Time separate uninstrumented, warmed A/B runs in alternating order. Use CUDA events around phases. A per-token synchronization would pollute the measurement.
2. **Make the equivalence test fail on the first changed bit.** Force identical prefixes first, then replay free sampling. Compare raw logits and post-transform 85-way scores as integer words, selected log-probs, stop lengths, tokens, environment replies and RNG state at every segment boundary. Verify the next learner update and optimizer state, behavior-weight reload, and eval resume. On all 48 terminal batches compare every ordered trajectory/outcome and the generator state. Preserve the existing rollout–learner KL exactly. Equal rewards or a small measured KL can hide changed bits.
3. **Measure the entire process.** Cover cold load, post-AdamW, long later-turn prefill, K up to 2,048, lag-version switches, validation and terminal eval at 32×8. Include native and any custom math/fixed-key arms that would receive the patch. Record allocated and reserved peaks, allocation timelines and context/non-PyTorch allocations with NVML/CUDA tracing. A sampled memory trace alone misses transient peaks. Promote only with a documented **whole-process peak <25 GiB**, bit equality and a reproducible wall-time improvement (or measured memory headroom for the ownership fix). Report per-phase median/p95, useful tokens/s and full terminal minutes. The memory figures above refer to different tensor lifetimes and cannot be summed into a peak reduction.
