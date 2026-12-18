# Four-bit matrix products in chess reinforcement learning

COMS 6998 High Performance Machine Learning · Columbia University · Fall 2026
Dr. Kaoutar El Maghraoui · Team5 · Hongfei Zhang (hz3045) · [@mom-3](https://github.com/mom-3)

[Experiment dashboard](https://github.com/mom-3/e2e-nvfp4-at-scale/tree/main/results/dashboard) · [Repository](https://github.com/mom-3/e2e-nvfp4-at-scale) · [Upstream setup and data instructions](UPSTREAM_README.md)

## Team contribution

**Hongfei Zhang (hz3045) — I was the sole member of Team5. My share of the team contribution was 100%.**

## Experiment index

The 600-update chess runs cover three combinations of forward and backward precision. The separate pretraining records use NVFP4 forward with BF16 or FP4 backward. Run labels below refer to the RL experiments.

| Run | Forward | Projection backward | Configuration |
|---|---|---|---|
| BF16 baseline | BF16 | BF16 | [BF16](configs/hpml/BF16.json) |
| Mixed | NVFP4 | BF16 | [Mixed](configs/hpml/Mixed.json) |
| FP4 | NVFP4 | NVFP4, round to nearest | [FP4](configs/hpml/FP4.json) |

The FP4 run simulates four-bit products on H100. The training probe records the gradient products in the full arm. The evaluation metadata retains the default backward field separately. Precision labels refer to the projection products and exclude the optimizer.

## Setup

- Qwen3-style 50M chess model, 12 layers, 85-token RL vocabulary. BF16 pretrained and supervised starting checkpoint.
- One H100 80 GB per run. PyTorch 2.9.1+cu129 and Transformers 4.51.3.
- Synchronous GRPO with 16 puzzles and 8 responses per puzzle. Microbatch 16. Prompt and response limits of 512 and 1,024 tokens. AdamW learning rate 0.00001, KL coefficient 0.001.
- Step 600 evaluation uses 1,484 puzzles, 8 samples per puzzle, evaluation seed 42 and batch size 32. Each row in the [paired file](results/dashboard/paired.csv) identifies one puzzle across the three runs. A one means at least one sample solved it.

## Logged measurements

| Run | Generation (s) | Actor update (s) | Full step (s) | Peak allocated (GiB) | Solved | Pass@8 |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 22.22 | 1.50 | 24.22 | 16.08 | 712 | 47.98% |
| Mixed | 25.93 | 1.62 | 28.01 | 17.04 | 675 | 45.49% |
| FP4 | 25.65 | 10.07 | 36.20 | 16.80 | 686 | 46.23% |

Each timing is the arithmetic mean of steps 1 through 600, including startup steps. The memory column gives the maximum logged PyTorch allocation. The probe recorded zero vocabulary differences in each run. GPU utilization was unavailable in the exported logs.

![Mean training reward by block of 20 steps. Blue is BF16, orange is Mixed and green is FP4.](results/dashboard/reward.svg)

Blue shows BF16, orange shows Mixed and green shows FP4. Each point covers 20 updates. [View timings, memory, throughput, pretraining and validation](results/dashboard/README.md).

## Reproduce the table

A CPU and Python 3.10 or newer suffice for the recorded-data check. It reads 1,800 steps and 1,484 paired outcomes and verifies the solve counts against the separate validation export.

```bash
git clone https://github.com/mom-3/e2e-nvfp4-at-scale.git
cd e2e-nvfp4-at-scale
python3 scripts/verify_records.py
```

## Repository layout and scope

- [Run settings](configs/hpml/) contain summaries of measured configurations.
- [Training source snapshots](src/hpml/) contain the four-bit treatment, projection precision module and KL probe from the experiment package. These files rely on the original worker environment and paths.
- [Step logs and validation](results/dashboard/) contain the inputs to the table check. No model weights or puzzle text are required for it.
- [Pretraining](pretraining/), [SFT](sft/) and [RL](rl/) contain the corresponding training code. The root requirements file pins the two recorded framework versions. The archive does not include a complete environment lock or hosted starting checkpoint for fresh training.

## AI tool use

| Tool | Use | Checks |
|---|---|---|
| ChatGPT and Codex | Slide drafts, speaker notes, performance interpretation, charts, document formatting, README, data extraction and verification utility | The utility checks step coverage and compares solve counts with the validation export. The slides were rendered and visually checked. |
| Gemini tutor | Presentation organization and discussion of the experimental results | The scaling figure and matched runs were checked against the project records. |

## Attribution and licensing

This work builds on [Understanding Reasoning Pretraining to Post-training](https://github.com/pavelslab-nyu/pre2post-chess). The [original README](UPSTREAM_README.md) includes data access and citation information. See the [RL license](rl/LICENSE) for its scope. This page grants no new license over third-party code or data.
