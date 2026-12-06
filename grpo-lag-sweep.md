# Stage 2 GRPO lag sweep

Last checked 2026-12-06 00:55 UTC.

Each new arm starts from its 50M SFT export and runs 160 learner updates at seed 42. The Spot A100 VMs run up to three arms each under CUDA MPS, with four training prompts and eight sampled responses per prompt. Each arm uses its exact delayed policy snapshot.

The 20-puzzle panel is evaluated every 8 updates. The full benchmark covers all five tiers and starts once all seven lags finish training on that VM. The k3 KL uses a positive log-ratio cap of 20.

Artifacts are under `gs://memorylayers/neon-chess-h100-50m/20261204/grpo-160/{precision}/lag-{S}/seed-42/`.

| Precision | VM | Zone | VM status | Prior 48-step arms complete |
|---|---|---|---|---:|
| BF16 | `neon-grpo-bf16` | us-central1-a | RUNNING | 6/6 |
| E4M3 | `neon-grpo-e4m3` | us-central1-a | RUNNING | — |
| NVFP4 | `neon-grpo-nvfp4` | us-central1-c | RUNNING | 6/6 |

| Precision | Lag | Archived updates | Status | Panel Pass@1 | Panel Pass@8 | KL k3 | ESS fraction | Weight drift | Logit drift |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 160/160 | Complete | 0.19375 | 0.5 | 9.0991e-05 | 0.99982 | 4.3162e-05 | 0.0032413 |
| BF16 | 2 | 160/160 | Complete | 0.20625 | 0.4 | 0.00010551 | 0.99978 | 4.4875e-05 | 0.003678 |
| BF16 | 4 | 160/160 | Complete | 0.20625 | 0.35 | 0.00037465 | 0.99918 | 4.4304e-05 | 0.0035925 |
| BF16 | 8 | 160/160 | Awaiting full eval | 0.2125 | 0.5 | 0.00015333 | 0.99969 | 4.449e-05 | 0.0033752 |
| BF16 | 16 | 160/160 | Complete | 0.2125 | 0.4 | 0.00047688 | 0.99907 | 4.6635e-05 | 0.003822 |
| BF16 | 32 | 160/160 | Awaiting full eval | 0.225 | 0.35 | 0.00078778 | 0.9983 | 4.4311e-05 | 0.0033678 |
| BF16 | 64 | 160/160 | Awaiting full eval | 0.20625 | 0.4 | 0.0015919 | 0.99712 | 4.5346e-05 | 0.0035114 |
| E4M3 | 0 | 160/160 | Awaiting full eval | 0.24375 | 0.5 | 0.0022813 | 0.99415 | 4.5211e-05 | 0.015461 |
| E4M3 | 2 | 160/160 | Awaiting full eval | 0.19375 | 0.3 | 0.0013163 | 0.99752 | 4.4074e-05 | 0.015263 |
| E4M3 | 4 | 160/160 | Awaiting full eval | 0.25 | 0.45 | 0.0016089 | 0.99691 | 4.5204e-05 | 0.015204 |
| E4M3 | 8 | 160/160 | Awaiting full eval | 0.19375 | 0.45 | 0.0011408 | 0.99776 | 4.2714e-05 | 0.0154 |
| E4M3 | 16 | 160/160 | Awaiting full eval | 0.19375 | 0.45 | 0.0020977 | 0.99522 | 4.4302e-05 | 0.01426 |
| E4M3 | 32 | 160/160 | Awaiting full eval | 0.225 | 0.45 | 0.0035453 | 0.99358 | 4.6914e-05 | 0.014257 |
| E4M3 | 64 | 160/160 | Awaiting full eval | 0.1875 | 0.45 | 0.0019009 | 0.99606 | 4.6783e-05 | 0.014895 |
| NVFP4 | 0 | 160/160 | Complete | 0.1625 | 0.5 | 0.014267 | 0.96897 | 4.2284e-05 | 0.050778 |
| NVFP4 | 2 | 160/160 | Complete | 0.20625 | 0.45 | 0.016165 | 0.97138 | 3.8325e-05 | 0.046361 |
| NVFP4 | 4 | 160/160 | Complete | 0.2 | 0.45 | 0.025149 | 0.86962 | 4.0027e-05 | 0.04284 |
| NVFP4 | 8 | 160/160 | Awaiting full eval | 0.15625 | 0.3 | 0.020476 | 0.94533 | 3.7162e-05 | 0.051053 |
| NVFP4 | 16 | 160/160 | Awaiting full eval | 0.1875 | 0.4 | 0.019668 | 0.96932 | 3.7381e-05 | 0.045183 |
| NVFP4 | 32 | 160/160 | Awaiting full eval | 0.20625 | 0.45 | 0.022421 | 0.96065 | 3.9841e-05 | 0.048331 |
| NVFP4 | 64 | 160/160 | Awaiting full eval | 0.175 | 0.45 | 0.022584 | 0.96031 | 3.9858e-05 | 0.044198 |

Full benchmark Pass@1 / Pass@8.

| Precision | Lag | Overall | B1 | B2 | B3 | B4 | B5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 0.267 / 0.484 | 0.614 / 0.865 | 0.401 / 0.719 | 0.200 / 0.479 | 0.086 / 0.260 | 0.027 / 0.100 |
| BF16 | 2 | 0.270 / 0.480 | 0.617 / 0.881 | 0.407 / 0.696 | 0.211 / 0.498 | 0.080 / 0.233 | 0.028 / 0.100 |
| BF16 | 4 | 0.273 / 0.490 | 0.627 / 0.868 | 0.400 / 0.719 | 0.218 / 0.491 | 0.084 / 0.278 | 0.029 / 0.100 |
| BF16 | 16 | 0.260 / 0.480 | 0.609 / 0.903 | 0.381 / 0.679 | 0.204 / 0.461 | 0.076 / 0.264 | 0.022 / 0.094 |
| NVFP4 | 0 | 0.250 / 0.480 | 0.570 / 0.874 | 0.385 / 0.706 | 0.200 / 0.483 | 0.072 / 0.274 | 0.013 / 0.069 |
| NVFP4 | 2 | 0.250 / 0.480 | 0.567 / 0.874 | 0.381 / 0.726 | 0.215 / 0.498 | 0.068 / 0.253 | 0.013 / 0.059 |
| NVFP4 | 4 | 0.248 / 0.470 | 0.546 / 0.848 | 0.397 / 0.709 | 0.207 / 0.464 | 0.064 / 0.243 | 0.018 / 0.087 |
