# In-place chess TPU port

**Launch status.** Four private Flex-start VMs were allocated in `memory-layers/europe-west4-a` under `tpu-runner@memory-layers.iam.gserviceaccount.com`. The original startup failed in Torch/XLA with `KeyError: 'ACCELERATOR_TYPE'`. The recovery supplies the single-host v6e-4 topology and loopback worker hostname explicitly. The original trainer bundle and the queued precision and lag settings are identical to those submitted. See [overnight results](overnight-results.md) for stage completion.

## What changed

- Original pretraining and SFT entry points, trainer loops, optimizers and checkpoint layouts remain in use. Both install the shared Qwen3 projection adapter before optimizer construction when a study precision is configured. The XLA path uses FP32 masters and AdamW states, BF16 local backward operands, FP32 backward dot products and the same backward rule for BF16, E4M3, NVFP4 and E4M6.
- The original `verl.trainer.main_ppo`, `RayPPOTrainer.fit`, DP actor update, reward manager and multi-turn chess loop remain in use. The new worker adapts HF token sampling and the model to a four-device XLA mesh. An immutable version ring supplies the behavior policy at `max(0, learner_version - S)` for each rollout group and checkpoints the ring, optimizer and sampling RNG. This controls policy age with a serial schedule.
- Fixed Black castling conversion using the solver side from FEN. Prompt attention masks now use lengths, which preserve a real token when BOS and PAD share an ID. The benchmark exclusion path matches puzzle IDs, source games and canonical raw/solve positions where available. The existing reward and environment rules otherwise remain in use.
- The Flex queue specifies one `ct6e-standard-4t` VM per precision in `memory-layers/europe-west4-a`. Each lane runs pretrain → SFT → GRPO at lags 0, 4 and 16. The bundle contains the original entry points and omits `overnight/train.py`. On completion the bootstrap requests a Compute Engine stop, with a ten-hour STOP limit as a backstop.

## Local checks

- The original pretrain and SFT entry points each completed an E4M3 update on CPU/XLA. Both exported FP32 tensors. The test found and fixed an Accelerate XLA checkpoint compatibility issue involving its wrapped dataloader.
- Four logical CPU/XLA devices matched the CPU quantizer fixtures for all four formats and the fixed local backward reference. Black kingside and queenside castling, BOS/PAD position IDs, and the two known benchmark puzzle IDs passed.
- The original verl loop completed two E4M3 GRPO updates on four logical CPU/XLA devices. Restoring the second actor checkpoint reproduced exact FP32 weights, AdamW moment dtypes, the three retained behavior versions and the sampling RNG. Ring retention passed at S = 0, 4 and 16. Local rollout used the upstream unconstrained chess protocol.
- Built the Flex delivery archive and checked four distinct Flex-start requests, the exact machine class, service account, zone and STOP policy. Prepared the common local inputs in `.git/inplace-assets`, including 512 traces from the upstream Stockfish CoT generator. GPU regressions have not been tested. The recovered physical TPU workers passed the four-chip preflight.

## TPU recovery checks

- The pinned Torch/XLA topology resolved four local chip ranks. Both shell scripts passed `bash -n`. Mocked bootstrap runs covered a failed worker and a successful stop request.
- BF16 completed 192 pretraining updates. The first SFT run failed because its input was one directory above the JSON. The corrected file pattern resolves the same 512 staged traces. The restarted BF16 worker loaded the completed pretraining checkpoint and entered SFT.
- Torch/XLA reported host fallbacks for `aten::exp2` and `aten::copysign.Tensor`. The replacement operations produced matching BF16-encoded values on 49,152 test inputs per format and operand class, including signed zeros and powers of two. CPU/XLA projection and gradient fixtures matched the previous outputs and emitted no ATen fallback counters.
- At 19:13 UTC the worker logs showed completed SFT batches on BF16 and completed pretraining batches on E4M3, E4M6 and NVFP4 after recovery. First pretraining batches on the patched quantized workers took 17–23 seconds. On the previous build, the first E4M3 and E4M6 batches took about 335 seconds.
- At the 19:18 UTC handoff, all four lanes had published their 192-step pretraining completion markers. Two independent pulls of the live SFT logs showed the first-epoch update counters advancing on every lane. Gradient accumulation was one, so each completed batch included an optimizer step.

| Precision | SFT updates at 19:16:35 UTC | SFT updates at 19:18:19–38 UTC |
|---|---:|---:|
| BF16 | 19 | 24 |
| FP8 E4M3 | 2 | 5 |
| E4M6 | 2 | 6 |
| NVFP4 | 1 | 2 |

## Git diff --stat

```text
 data_preprocessing/decontaminate.py             |  27 +--
 llm_tokens/chess/projection_precision.py        | 126 ++++++++++++++
 llm_tokens/chess/puzzle_exclusions.py           |  62 +++++++
 llm_tokens/chess/xla_ops.py                     |  17 ++
 pretraining/training/trainer_hf.py              |  22 ++-
 rl/verl/reward_function.py                      |  10 +-
 rl/verl/reward_function_multiturn.py            |   8 +-
 rl/verl/trainer/main_ppo.py                     |  41 +++--
 rl/verl/trainer/ppo/chess_diagnostics.py        |  46 +++++
 rl/verl/trainer/ppo/ray_trainer.py              |  49 +++++-
 rl/verl/utils/dataset/rl_dataset.py             |  13 +-
 rl/verl/utils/debug/performance.py              |   2 +
 rl/verl/workers/actor/dp_actor.py               |  42 ++++-
 rl/verl/workers/fsdp_workers.py                 |  75 +++++----
 rl/verl/workers/rollout/hf_rollout.py           |  74 ++++++++
 rl/verl/workers/xla_workers.py                  | 195 +++++++++++++++++++++
 scripts/chess_flex/bootstrap.sh                 |  89 ++++++++++
 scripts/chess_flex/controller.py                | 214 ++++++++++++++++++++++++
 scripts/chess_flex/worker.sh                    | 100 +++++++++++
 sft/cot_generation/puzzle_sequence_generator.py |   9 +
 sft/scripts/train/run_sft.py                    |   8 +
 sft/training/sft_trainer.py                     |  40 ++++-
 22 files changed, 1176 insertions(+), 93 deletions(-)
```
