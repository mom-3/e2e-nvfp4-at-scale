# BF16 learner with NVFP4 rollouts

Last checked 2026-12-06 01:57 UTC. All four arms and the combined full benchmark are verified in GCS. VM deleted.

The four seed-42 arms start from the archived 50M BF16 SFT model and run 160 GRPO updates. The BF16 learner and reference use a separate NVFP4 behavior model for every lag. Training samples from the delayed learner snapshot, and evaluation samples from the latest learner state. The 20-puzzle panel runs every eight updates using Schulman k3 KL diagnostics. The full benchmark uses batch size 64 over all 1,484 B1–B5 puzzles, with one evaluation at a time.

Artifacts are under `gs://memorylayers/neon-chess-h100-50m/20261204/grpo-160/rollout-nvfp4/`.

| Lag | Archived steps | Status | Panel Pass@1 / Pass@8 | KL k3 | ESS fraction | Weight / logit drift |
|---:|---:|---|---|---:|---:|---|
| 0 | 160/160 | Verified | 0.23125 / 0.55 | 0.024539 | 0.90296 | 4.2447e-05 / 0.0036851 |
| 4 | 160/160 | Verified | 0.24375 / 0.5 | 0.028878 | 0.92703 | 4.5599e-05 / 0.0033026 |
| 16 | 160/160 | Verified | 0.25625 / 0.55 | 0.017345 | 0.96306 | 4.6717e-05 / 0.0037964 |
| 64 | 160/160 | Verified | 0.21875 / 0.45 | 0.031431 | 0.95031 | 4.6164e-05 / 0.0032507 |

| Lag | Overall Pass@1 / Pass@8 | B1 | B2 | B3 | B4 | B5 |
|---:|---|---|---|---|---|---|
| 0 | 0.2591 / 0.4811 | 0.5810 / 0.8613 | 0.3863 / 0.6923 | 0.2168 / 0.5094 | 0.0777 / 0.2465 | 0.0270 / 0.1031 |
| 4 | 0.2492 / 0.4852 | 0.5774 / 0.8839 | 0.3633 / 0.7023 | 0.2041 / 0.5019 | 0.0690 / 0.2431 | 0.0246 / 0.1000 |
| 16 | 0.2529 / 0.4778 | 0.5742 / 0.8581 | 0.3700 / 0.6722 | 0.2228 / 0.5206 | 0.0651 / 0.2326 | 0.0266 / 0.1125 |
| 64 | 0.2514 / 0.4764 | 0.5879 / 0.8710 | 0.3708 / 0.6856 | 0.1985 / 0.4682 | 0.0625 / 0.2535 | 0.0281 / 0.1062 |
