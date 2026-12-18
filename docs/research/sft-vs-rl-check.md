# Stage 1 SFT vs. Stage 2 GRPO

Pass@1 / Pass@8 on the 1,484-puzzle B1–B5 benchmark, with seed 42 and eight samples per puzzle. The SFT checkpoints are evaluated before RL at batch size 64. The GRPO columns use the archived step-160 results at lag 0 as the reference for each precision.

| Precision | Tier | SFT step 0 | GRPO step 160, lag 0 | Change in percentage points |
|---|---|---:|---:|---:|
| BF16 | overall | 26.13% / 49.33% | 26.74% / 48.38% | +0.61 / -0.94 |
| BF16 | B1 | 60.20% / 86.77% | 61.41% / 86.45% | +1.21 / -0.32 |
| BF16 | B2 | 37.58% / 70.90% | 40.05% / 71.91% | +2.47 / +1.00 |
| BF16 | B3 | 21.72% / 52.06% | 19.99% / 47.94% | -1.73 / -4.12 |
| BF16 | B4 | 7.68% / 26.04% | 8.55% / 26.04% | +0.87 / +0.00 |
| BF16 | B5 | 2.70% / 11.56% | 2.70% / 10.00% | +0.00 / -1.56 |
| E4M3 | overall | 26.11% / 48.45% | 26.81% / 47.71% | +0.70 / -0.74 |
| E4M3 | B1 | 60.08% / 87.10% | 59.84% / 85.81% | -0.24 / -1.29 |
| E4M3 | B2 | 38.42% / 70.90% | 41.35% / 70.90% | +2.93 / +0.00 |
| E4M3 | B3 | 20.60% / 48.31% | 21.58% / 46.44% | +0.98 / -1.87 |
| E4M3 | B4 | 8.46% / 27.43% | 7.90% / 25.35% | -0.56 / -2.08 |
| E4M3 | B5 | 2.19% / 9.06% | 2.62% / 10.31% | +0.43 / +1.25 |
| NVFP4 | overall | 24.05% / 48.11% | 24.97% / 47.98% | +0.92 / -0.13 |
| NVFP4 | B1 | 54.68% / 86.77% | 56.98% / 87.42% | +2.30 / +0.65 |
| NVFP4 | B2 | 37.33% / 70.90% | 38.55% / 70.57% | +1.21 / -0.33 |
| NVFP4 | B3 | 18.54% / 45.69% | 20.04% / 48.31% | +1.50 / +2.62 |
| NVFP4 | B4 | 6.68% / 25.69% | 7.25% / 27.43% | +0.56 / +1.74 |
| NVFP4 | B5 | 2.19% / 11.56% | 1.33% / 6.88% | -0.86 / -4.69 |

Archived SFT JSON results are under `gs://memorylayers/neon-chess-h100-50m/20261204/grpo-160/sft-baseline/{bf16,e4m3,nvfp4}/full_eval.json`.
The archived GRPO JSON does not record evaluation batch size.
