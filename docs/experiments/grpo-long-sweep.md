# Long-CoT GRPO sweep

Last checked 2026-12-07 10:32 UTC. **100% COMPLETE (25/25 arms + 3/3 SFT baselines verified, all 9 Spot VMs deleted).**

Training uses base commit `6532415`, seed 42, 160 updates, validation every 8 updates, and checkpoints every 32. The response budget is 1,024 tokens and model context is 2,048 tokens. Each Spot A100 runs up to two training arms under CUDA MPS.

Training and validation prompt batches are 16 and 20. Each PPO minibatch contains all 128 rollouts from 16 training prompts with eight samples each. PPO microbatches are 8, and reference and rollout log-prob microbatches are 16. Learning rate is 1e-5 and the KL coefficient is 0.001.

Each VM finishes training before it starts full B1–B5 evaluation. Evaluations run serially at batch size 32 with eight samples per puzzle. Each baseline uses its Stage 1 export at step 0.

Artifacts are under `gs://memorylayers/neon-chess-h100-50m/20261204/grpo-long-160/`. The helper bundle includes fused Triton activation quantization. The primaries and helpers train disjoint lag assignments and wait for all lags in their precision group to finish before evaluating.

| VM | Assigned lags | SFT archive | VM status | Verified final evaluations | Step-0 baseline |
|---|---|---|---|---:|---|
| `neon-grpo-long-bf16` | 0, 2, 4, 8, 16, 32 | Ready | Deleted | 6/6 | Verified |
| `neon-grpo-long-e4m3` | 0, 2, 4, 8 | Ready | Deleted | 4/4 | Verified |
| `neon-grpo-long-nvfp4` | 0, 2, 4, 8 | Ready | Deleted | 4/4 | Verified |
| `neon-grpo-long-rollout-nvfp4` | 0, 4, 16, 64 | Ready | Deleted | 4/4 | — |
| `neon-grpo-long-bf16-b` | 64 | Ready | Deleted | 1/1 | — |
| `neon-grpo-long-e4m3-b` | 16, 32 | Ready | Deleted | 2/2 | — |
| `neon-grpo-long-e4m3-c` | 64 | Ready | Deleted | 1/1 | — |
| `neon-grpo-long-nvfp4-b` | 16, 32 | Ready | Deleted | 2/2 | — |
| `neon-grpo-long-nvfp4-c` | 64 | Ready | Deleted | 1/1 | — |

| Group | Lag | Archived updates | Overall Pass@1 / Pass@8 | B1 | B2 | B3 | B4 | B5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 0 | 160/160 | 19.68% / 43.19% | 45.89% / 81.61% | 29.77% / 64.88% | 15.36% / 41.95% | 4.86% / 18.75% | 1.80% / 8.75% |
| bf16 | 2 | 160/160 | 19.87% / 42.92% | 46.45% / 79.68% | 29.93% / 63.88% | 15.40% / 42.70% | 5.25% / 20.49% | 1.60% / 8.12% |
| bf16 | 4 | 160/160 | 19.88% / 43.46% | 46.69% / 82.58% | 29.18% / 62.88% | 15.36% / 42.70% | 5.56% / 21.88% | 1.88% / 7.50% |
| bf16 | 8 | 160/160 | 19.92% / 45.42% | 45.08% / 79.35% | 30.56% / 66.56% | 15.73% / 46.82% | 5.38% / 23.96% | 2.19% / 10.94% |
| bf16 | 16 | 160/160 | 19.18% / 44.95% | 44.96% / 81.94% | 28.51% / 65.89% | 14.04% / 44.94% | 5.08% / 20.14% | 2.46% / 11.88% |
| bf16 | 32 | 160/160 | 17.87% / 43.94% | 42.02% / 81.94% | 26.71% / 65.22% | 13.67% / 44.94% | 4.34% / 18.75% | 1.88% / 9.06% |
| bf16 | 64 | 160/160 | 17.98% / 45.22% | 40.32% / 81.61% | 27.68% / 65.55% | 14.51% / 44.19% | 4.56% / 22.57% | 2.27% / 12.19% |
| bf16 | SFT baseline | 0 | 14.97% / 44.47% | 33.83% / 77.42% | 22.07% / 66.56% | 12.27% / 48.69% | 4.82% / 21.18% | 1.45% / 9.38% |
| e4m3 | 0 | 160/160 | 19.02% / 43.33% | 42.18% / 78.71% | 29.89% / 66.22% | 15.12% / 41.20% | 5.90% / 23.26% | 1.48% / 7.50% |
| e4m3 | 2 | 160/160 | 19.68% / 45.55% | 43.75% / 80.32% | 30.27% / 67.22% | 15.50% / 46.44% | 6.16% / 23.26% | 2.11% / 10.94% |
| e4m3 | 4 | 160/160 | 19.81% / 46.16% | 44.56% / 80.97% | 29.68% / 67.56% | 15.73% / 46.44% | 6.51% / 25.35% | 1.99% / 10.94% |
| e4m3 | 8 | 160/160 | 19.52% / 45.28% | 43.59% / 79.68% | 30.27% / 66.89% | 15.36% / 46.44% | 5.86% / 23.61% | 1.91% / 10.31% |
| e4m3 | 16 | 160/160 | 18.89% / 46.29% | 41.98% / 82.26% | 28.43% / 69.90% | 15.54% / 43.82% | 5.86% / 24.65% | 2.15% / 10.94% |
| e4m3 | 32 | 160/160 | 18.53% / 47.10% | 42.18% / 82.90% | 27.72% / 69.90% | 14.56% / 45.69% | 5.73% / 26.39% | 1.88% / 10.94% |
| e4m3 | 64 | 160/160 | 17.01% / 45.96% | 38.39% / 80.97% | 24.62% / 64.55% | 14.23% / 49.81% | 5.08% / 21.88% | 2.27% / 13.12% |
| e4m3 | SFT baseline | 0 | 15.03% / 48.11% | 33.63% / 82.26% | 21.66% / 71.24% | 13.06% / 51.31% | 4.90% / 24.65% | 1.56% / 11.88% |
| nvfp4 | 0 | 160/160 | 16.81% / 39.76% | 39.07% / 76.45% | 25.92% / 58.86% | 13.01% / 37.83% | 3.99% / 18.06% | 1.45% / 7.50% |
| nvfp4 | 2 | 160/160 | 17.08% / 41.37% | 38.79% / 78.71% | 26.96% / 62.21% | 13.06% / 39.33% | 4.30% / 19.10% | 1.68% / 7.50% |
| nvfp4 | 4 | 160/160 | 14.47% / 37.60% | 33.43% / 73.87% | 22.20% / 56.86% | 11.28% / 33.71% | 3.26% / 15.62% | 1.64% / 7.50% |
| nvfp4 | 8 | 160/160 | 14.87% / 38.95% | 34.44% / 75.16% | 23.16% / 60.54% | 11.75% / 36.33% | 3.47% / 17.36% | 1.02% / 5.31% |
| nvfp4 | 16 | 160/160 | 14.26% / 38.88% | 32.54% / 76.13% | 21.91% / 57.53% | 11.47% / 36.33% | 4.04% / 19.10% | 0.94% / 5.31% |
| nvfp4 | 32 | 160/160 | 12.48% / 38.07% | 28.83% / 73.55% | 18.69% / 57.53% | 9.88% / 35.58% | 3.52% / 17.71% | 1.09% / 5.94% |
| nvfp4 | 64 | 160/160 | 12.51% / 38.81% | 28.91% / 72.26% | 18.60% / 56.19% | 10.21% / 38.95% | 3.12% / 18.40% | 1.29% / 8.44% |
| nvfp4 | SFT baseline | 0 | 9.70% / 33.96% | 22.98% / 67.42% | 13.84% / 50.50% | 7.58% / 30.34% | 2.56% / 13.54% | 1.17% / 7.50% |
| rollout-nvfp4 | 0 | 160/160 | 0.20% / 1.28% | 0.56% / 3.87% | 0.29% / 1.34% | 0.14% / 1.12% | 0.00% / 0.00% | 0.00% / 0.00% |
| rollout-nvfp4 | 4 | 160/160 | 0.99% / 5.26% | 2.38% / 12.26% | 1.59% / 7.69% | 0.70% / 4.49% | 0.17% / 1.39% | 0.04% / 0.31% |
| rollout-nvfp4 | 16 | 160/160 | 13.83% / 36.73% | 32.98% / 73.87% | 21.20% / 53.85% | 10.16% / 34.46% | 3.30% / 15.28% | 0.94% / 5.94% |
| rollout-nvfp4 | 64 | 160/160 | 15.34% / 40.84% | 36.05% / 75.81% | 22.83% / 60.54% | 11.80% / 40.07% | 4.30% / 20.14% | 1.17% / 7.81% |
