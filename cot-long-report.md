# Long-CoT Stockfish SFT corpus

Last checked 2026-12-06 13:09 UTC. **87/87** fleet shard receipts verified.

The six Spot workers use the original Stage 1 CSV filtering and Stockfish 16 with the exact 8-candidate, 10-trajectory, depth-20 settings, seed 42 and 60 workers per shard. The reconstructed CSV matched the source positions and moves for all 34,283 examples across the 87 earlier Stage 1 shards.

There are 43,500 source rows across 85 training and two holdout shards. The generator may skip unusable rows.

| Worker | Shards | Verified | State |
|---|---|---:|---|
| neon-cot-long-gen | 0–14 | 15/15 | Deleted |
| neon-cot-long-gen-1 | 15–29 | 15/15 | Deleted |
| neon-cot-long-gen-2 | 30–44 | 15/15 | Deleted |
| neon-cot-long-gen-3 | 45–58 | 14/14 | Deleted |
| neon-cot-long-gen-4 | 59–72 | 14/14 | Deleted |
| neon-cot-long-gen-5 | 73–86 | 14/14 | Deleted |

| Scope | Examples | Median | Mean | P90 |
|---|---:|---:|---:|---:|
| Shard 0 thought | 500 | 429.0 | 490.508 | 529.1 |
| Shard 0 SFT target | 500 | 445.0 | 506.804 | 545.0 |
| Full corpus thought | 34283 | 472 | 521.5212787679025 | 601.0 |
| Full corpus SFT target | 34283 | 491 | 540.7204737041683 | 623.0 |

Corpus `gs://memorylayers/neon-chess-h100-50m/20261204/shared-cot-long.tar` and `gs://memorylayers/neon-chess-h100-50m/20261204/cot-long-manifest.json`.
GCS archive generation `1796555962415470` verified.

SFT uses commit `6532415`, three epochs, context 3,072, seed 42, learning rate `3e-4`, and batch 4 with 16 gradient accumulation steps. All three starting pretraining checkpoints were read back from GCS and verified to contain 47,284,736 finite FP32 parameters each.

| Precision | SFT state |
|---|---|---|
| bf16 | Verified and VM deleted. `1796559367049277 / 757606400 / WR8c7Q==` |
| e4m3 | Verified and VM deleted. `1796561806916130 / 758016000 / npSuXg==` |
| nvfp4 | Verified and VM deleted. `1796562515820325 / 758016000 / qVUBZA==` |

## Completion verification

The GCS corpus archive was read back at generation `1796555962415470`. All 87 shard SHA-256 digests matched, and the embedded manifest matched the standalone manifest at generation `1796555967529408`.

The three final checkpoint archives were read back from GCS. Each matched its pinned pretraining checkpoint, corpus generation, and training settings, and contained 47,245,312 finite FP32 parameters. At 13:09 UTC, all six CPU VMs and all three A100 VMs had been deleted. The fleet inventory was empty in both `memorylayers` and `memory-layers`.
