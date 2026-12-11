# Overnight chess pilot

Queue order is BF16 → NVFP4 on slice 1 and E4M3 → optional E4M6 on slice 2.
Each precision gets one pretrain and one SFT run, then GRPO at lags 0, 4 and 16.
FP32 master weights and AdamW, fixed BF16/FP32 backward. NVFP4 and E4M3 use numerical emulation.
GRPO samples bounded thoughts and constrains committed moves to the current board's legal moves.

| Slice | Forward | Stage | Lag | Updates | Train reward or mean loss | Eval pass@1 / pass@8 | Completed UTC |
|---:|---|---|---:|---:|---:|---:|---|

Raw metrics and worker logs are in `/home/underfrog/pre2post-chess/.git/overnight/1203b`.

## In-place Flex-start queue

| Precision | VM status | Pretrain UTC | SFT UTC | GRPO lags complete |
|---|---|---|---|---|
| bf16 | RUNNING | 2026-12-03T19:05:27Z | — | — |
| e4m3 | RUNNING | 2026-12-03T19:14:47Z | — | — |
| nvfp4 | RUNNING | 2026-12-03T19:14:33Z | — | — |
| e4m6 | RUNNING | 2026-12-03T19:14:51Z | — | — |

Per-update JSONL and worker logs are in `/home/underfrog/pre2post-chess/.git/neon-flex/1203-private`.

**Spot launch verification.** Source pin `ba6a0dd`. The NVFP4 live worker recorded pretraining optimizer step 16 with finite loss 3.5549 by 20:39 UTC on 2026-12-03. E4M6 recorded pretraining optimizer step 16 with finite loss 3.4728 by 21:32 UTC. Both lanes saved their 192-step pretraining output and advanced into SFT. The BF16 and FP8 E4M3 requests expired in us-east1-d and were requeued in europe-west4-a. The first reachable E4M3 worker reached 21 completed optimizer updates before Spot preemption. BF16 reached two completed optimizer updates on a replacement, then lost that worker as well. Those attempts ended before the first checkpoint at update 50.

**December 4 checkpoint status.** By 00:16 UTC, all four exact-source Spot lanes had completed 192 pretraining optimizer updates, and all four final pretraining checkpoints had been archived. Cloud TPU then preempted the FP8 E4M3 worker for maintenance. The archived checkpoint allows its replacement to start SFT.

**BF16 numerical failure.** The BF16 GRPO rollout failed at its first sampling operation. Inspection of the archived tensors found nonfinite values in 68 of 69 BF16 SFT model tensors and in zero of 69 BF16 pretraining model tensors. The final SFT optimizer checkpoint also contained nonfinite values in 136 of 204 tensor states, so the failure was already present before rollout. Two shortened CPU and CPU/XLA diagnostic updates remained finite and did not reproduce the physical TPU run. The controller deleted the failed BF16 Spot VM. The finite pretraining checkpoint and the failure logs are retained. The source is still pinned to `ba6a0dd`.

## Spot Cloud TPU queue

| Precision | Zone | Spot status | Pretrain UTC | SFT UTC | GRPO lags done |
|---|---|---|---|---|---|
| bf16 | europe-west4-a | Deleted, exit 1 | 2026-12-04T00:14:43Z | 2026-12-04T00:44:41Z | — |
| e4m3 | europe-west4-a | PROVISIONING | 2026-12-04T00:07:07Z | — | — |
| e4m6 | europe-west4-a | PROVISIONING | 2026-12-03T21:46:48Z | — | — |
| nvfp4 | europe-west4-a | PROVISIONING | 2026-12-03T20:57:59Z | — | — |

Worker logs and retained metrics are in `/home/underfrog/pre2post-chess/.git/neon-spot/1203`.

## Matched 50M run status, December 4 at 17:15 UTC

| Precision | Stage | Last verified result |
|---|---|---|
| BF16 | H100 pretrain | Completed and archived. Last logged update 26,700 of 26,702. Training loss 0.5335, validation loss 0.5287, 4.010 h. The existing run report records 47,284,736 finite FP32 parameters. |
| BF16 | SFT | Last H100 driver snapshot recorded exit 1 as SFT started. GCS contains the 87-shard SHA-256 manifest. No SFT checkpoint was present in the run prefix. |
| FP8 E4M3 | Spot pretrain, SFT, GRPO | Provisioning rejected in europe-west4-a. |
| NVFP4 | Spot pretrain, SFT, GRPO | Provisioning rejected in us-east1-d. |
| BF16 | Spot GRPO | Pending an archived BF16 SFT checkpoint. |

The BF16 pretraining archive is at `gs://memorylayers/neon-chess-h100-50m/20261204/bf16/pretrain.tar`. GCS confirmed generation `1796371678120849`, size 2,652,876,800 bytes and MD5 `29sfhN+SS4+1CXzuiW32YA==`.

Cloud TPU requires `iam.serviceAccounts.actAs` on `tpu-runner@memory-layers.iam.gserviceaccount.com` for the provisioning principal. Both Spot queues and a direct Spot VM retry were rejected. The H100 service account lacks `compute.instances.get`, the previous H100 operator credential requires interactive reauthentication, and SSH to the recorded internal address timed out. The current H100 power and billing state is unverified.

Pass@1, Pass@8, B1–B5, KL, ESS and single-step drift are unavailable for the matched run. The local HEAD resolves to `424c6c4`. The pre-existing working-tree change to `pretraining/training/trainer_hf.py` was preserved. The historical H100 run used the staged source described in its run report.

### Director update

H100 access was restored. BF16 SFT restarted from the existing final pretraining checkpoint using clean source at `424c6c4`. The nested CoT glob resolved all 87 verified shards, split into 85 train and two holdout files. The shared input is archived as `gs://memorylayers/neon-chess-h100-50m/20261204/shared-cot.tar` (generation `1796405050771552`).

Both Spot retries still returned the service account attachment error. The caller now tests positive for `iam.serviceAccounts.actAs`. The effective `iam.disableCrossProjectServiceAccountUsage` policy is enforced in `memory-layers`, where the required identity resides. No matched Spot lane has been provisioned.

The H100 trainer loaded 33,845 training examples and began epoch 1 of 3. The final BF16 SFT checkpoint and downstream metrics are pending. The effective `constraints/iam.disableCrossProjectServiceAccountUsage` policy in `memory-layers` is enforced, even though the caller now has `iam.serviceAccounts.actAs`. No new Spot queue was present in either zone after the retry.

### Blockwise FP8 and Spot provisioning

Cloud TPU accepted `neon-chess-50m-e4m3-queue` in `europe-west4-a` and `neon-chess-50m-nvfp4-queue` in `us-east1-d`. Both are Spot v6e-4 requests submitted as `tpu-runner@memory-layers.iam.gserviceaccount.com` with the default VM identity from `memorylayers`. Both initially reported `WAITING_FOR_RESOURCES`.

Commit `08b13f8` was pushed to `origin/main`. E4M3 uses 128×128 weight-block and 1×128 activation-tile scaling. The CPU check matched PyTorch E4M3FN output on full blocks, partial blocks, and all-zero weights and confirmed finite backward. NVFP4, E4M6 and BF16 produced the same outputs as the previous implementation in the CPU check. The pending Spot lanes use the new commit, which includes the earlier SFT finite-check fix. The running H100 BF16 lane uses `424c6c4`.

Spot polling and deployment logs are under `.git/neon-spot/50m`. Training metrics for those lanes are pending placement.

The matched pretraining corpus is now staged as `gs://memorylayers/neon-chess-h100-50m/20261204/shared-pretrain.tar` (generation `1796406028203993`, 8,276,090,880 bytes). The TPU guest verifies all 1,802 shard digests from the existing pretraining manifest before training.

At 17:41 UTC, Google Cloud reported billing disabled on `jz-rl-h100-4`. The H100 was last observed at 7,780 of 8,462 batches in epoch 2 of 3. Update 930 logged finite loss 0.2248 and token accuracy 0.9431. GCS still held only the BF16 pretraining archive. The Spot fallback request `neon-chess-50m-bf16-queue` in `europe-west4-a` uses source `424c6c4` and the verified BF16 pretraining weights. It will run full SFT followed by the six GRPO lags if the H100 SFT artifact is still absent on placement.

## Active matched 50M runs

Last check 2026-12-05 03:19 UTC. The Spot bootstrap verified the 87-shard CoT archive against the original digests after relocating the H100 paths. BF16 uses `424c6c4`; E4M3 and H100 NVFP4 use `08b13f8`.

| Lane | Last observed state | Latest progress | Archived stages |
|---|---|---|---|
| bf16 Spot | ACTIVE | step 10, loss 3.1288 | — |
| e4m3 Spot | WAITING_FOR_RESOURCES | — | — |
| NVFP4 H100 | sft, driver running | step 1206, loss 0.2241 | pretrain |

### H100-only handoff on December 5

The BF16 and E4M3 Spot queues and their polling processes were removed. The replacement H100 queue will archive NVFP4 SFT, run BF16 SFT from the archived pretraining checkpoint, then run blockwise E4M3 pretraining and SFT. Its shutdown gate requires all six final checkpoints in GCS. Current progress is recorded in `h100-50m-pretrain-sft.md`.
