# H100 Chess E2E 50M Pretrain and SFT

**Hardware and source.** Spot `neon-h100-wave1`, one full NVIDIA H100 80 GB in `jz-rl-h100-4/us-central1-a`. Synced the working tree of `mom-3/e2e-nvfp4-at-scale` at HEAD `610a0c8175545984b2a069cf573e886fcb9ecf9f`. Pavel's original `pretraining/scripts/train/train_hf.py` and `sft/scripts/train/run_sft.py` run via single-process PyTorch CUDA and Accelerate. The staged copy adds finite-loss/gradient checks to pretrain and first-update logging to both trainers. The boot disk is set to survive preemption.

**Matched settings.** Qwen3 12 × 512, 47.243M tied pretrain parameters. Seed 42, 32 × 2 × 1,024 tokens per optimizer update, 26,702 updates and **1,749,942,272 input tokens per precision**. Shared E2E forward projection adapter, FP32 master weights and AdamW, BF16 saved backward operands and FP32 backward matmuls. FP8 and NVFP4 are quantize/dequantize numerical interventions using common BF16 GEMMs. SFT uses three epochs, seed 42, context 3,072 and the upstream launcher LR of 3e-4.

**Data.** Ordered slice of Pavel's revision-pinned pretrain corpus, 1,800 training shards and two held out. SFT uses one shared Stockfish trace corpus from Pavel's puzzle pool after removing benchmark matches by ID, game and position. The trace-generation budget is 87 shards of 500 source positions, with 85 train shards and two held-out shards. The upstream generator skips missing or unusable PGNs. The shared generator uses Stockfish 16, seed 42, 2 candidates, 2 trajectories (4 for the injected answer) and depth-2 rollouts. Source file digests are checked before use. [Pretrain corpus](https://huggingface.co/datasets/pavelslab-nyu/pretrain_v1_54B/tree/81064f21579377904e99259e07c2bd40ffc54805) · [SFT puzzle pool](https://huggingface.co/datasets/pavelslab-nyu/chess_puzzle_training_datasets/tree/fee1968d069cdc7f1a79d96654982dbe9384638c)

Pretrain shards staged 1802/1,802. CoT shards staged 87/87.
Current CoT shard status: `Generating: 100%|██████████| 500/500 [00:11<00:00, 42.56it/s]`.

Driver exited with status 1. Latest driver log: `Verified 47284736 finite FP32 parameters in /home/underfrog/pre2post-chess/h100-runs/bf16/pretrain/base/final`.

| Precision | Stage | Started UTC | Latest update | First loss | Latest loss | Validation loss | Runtime | Checkpoint |
|---|---|---|---:|---:|---:|---:|---:|---|
| BF16 | pretrain | 2026-12-04T04:05:21Z | 26700 | 4.4978 | 0.5335 | 0.5287 | 4.010 h | `gs://memorylayers/neon-chess-h100-50m/20261204/bf16/pretrain.tar` (generation 1796371678120849) |
| BF16 | sft | 2026-12-04T08:05:57Z | — | — | — | — | — | Pending |
| E4M3 | pretrain | — | — | — | — | — | — | Pending |
| E4M3 | sft | — | — | — | — | — | — | Pending |
| NVFP4 | pretrain | — | — | — | — | — | — | Pending |
| NVFP4 | sft | — | — | — | — | — | — | Pending |

## BF16 SFT restart on December 4

H100 access was restored. The original SFT command pointed at the parent CoT directory. The trainer only scans one directory level for a literal directory argument, so it exited before training with `No training files specified in config.data.train_files`. A staging retry passed individual paths to the single-value CLI argument and exited during argument parsing.

The active retry uses a quoted glob for the nested trace files and a clean source export of `424c6c4`. It starts from the existing finite BF16 pretraining checkpoint with seed 42, context 3,072, learning rate 3e-4, three epochs and finite checks. All 87 shard hashes passed. The trainer confirmed 85 training files and two holdout files. Its live log is `h100-runs/bf16/sft-424c6c4.log` on the H100.

The restarted trainer loaded 33,845 training examples and began epoch 1 of 3 on the H100. A local polling process checked the run every 45 seconds. It was retired before restarting the H100 for NVFP4 so the previous BF16 shutdown logic could not affect the new job.

At 17:41 UTC, both Compute Engine SSH and instance describe returned a billing-disabled error for `jz-rl-h100-4`. The last observed progress was 7,780 of 8,462 batches in the second SFT epoch. The last captured finite training record was update 930 with loss 0.2248 and token accuracy 0.9431. The H100 final SFT archive was absent when checked. The latest verified BF16 checkpoint in GCS is the final pretraining checkpoint, so the BF16 Spot fallback will start SFT from those weights unless the H100 SFT archive becomes available first.

## Matched 50M H100 queue

Last check 2026-12-05 09:18 UTC. Active lane `e4m3`. VM status `RUNNING`.

Execution order is NVFP4, BF16 SFT from the archived BF16 pretraining checkpoint, then blockwise E4M3. The queue uses source `08b13f8`, seed 42, 1,800 pretraining shards plus two holdouts, and 85 SFT training shards plus two holdouts for three epochs.

| Precision | Stage | Started UTC | First step / loss | Latest step / loss | GCS generation / bytes / MD5 |
|---|---|---|---|---|---|
| nvfp4 | pretrain | 2026-12-04T19:28:27Z | 1 / 4.4989 | 26702 / 0.5356 | 1796438033065786 / 195297280 / nbPiqXT2I2ClosAsF72oKw== |
| nvfp4 | sft | 2026-12-05T02:33:15Z | 1 / 7.5031 | 1587 / 0.1327 | 1796441539427147 / 758128640 / Xj/JalQ0DoaX3oYiZSSLsA== |
| bf16 | pretrain | — | — | — | 1796371678120849 / 2652876800 / 29sfhN+SS4+1CXzuiW32YA== |
| bf16 | sft | 2026-12-05T03:32:35Z | 1 / 6.0651 | 1587 / 0.1010 | 1796442926395484 / 756930560 / ZBWOjL8Xm87JnGCHT/nemQ== |
| e4m3 | pretrain | 2026-12-05T03:55:41Z | 1 / 4.5020 | 22557 / 0.5388 | — |
| e4m3 | sft | — | — | — | — |

Archives are under `gs://memorylayers/neon-chess-h100-50m/20261204/<precision>/`.
nvfp4 pretrain evaluation record `[eval] final step 26702 loss=0.5356 entropy_per_token=0.5330`.

## E4M3 completion on Spot A100

E4M3 pretraining and SFT finished on the Spot A100 with source `268f532`. Both archives passed GCS CRC32C readback and contain the final model. The VM `neon-a100-e4m3` was deleted.

| Stage | GCS generation | Bytes | CRC32C |
|---|---:|---:|---|
| Pretrain | 1796509793195536 | 189952000 | `b8INrA==` |
| SFT | 1796514690228052 | 758046720 | `Pvy+fw==` |

Archives are under `gs://memorylayers/neon-chess-h100-50m/20261204/e4m3/`.
