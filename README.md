# HPML Final Project: Four-bit matrix products in chess reinforcement learning

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

## Team Information

- **Team ID:** Team5
- **Member:** Hongfei Zhang (hz3045, GitHub [@mom-3](https://github.com/mom-3)), sole team member

### Contribution Statements

**Hongfei Zhang (hz3045) — I was the sole member of Team5. My share of the team contribution was 100%.**

## Submission Links

| Item | Link or status |
| --- | --- |
| GitHub repository | [mom-3/e2e-nvfp4-at-scale](https://github.com/mom-3/e2e-nvfp4-at-scale) |
| Experiment-tracking dashboard | [Public comparison and CSV files](https://github.com/mom-3/e2e-nvfp4-at-scale/tree/main/results/dashboard) |
| Final report | `deliverables/Team5_HPML_Final_Report.pdf` is pending |
| Final presentation | Presented separately. The presentation file is outside this checkout. |

## 1. Problem Statement

Can a chess policy learn with four-bit matrix products in both directions of reinforcement learning training? This study measures generation time, actor-update time, peak allocation and puzzle solving under three precision settings. The training runs simulate NVFP4 on an H100.

## 2. Model and Setup

- **Model:** 50M-parameter Qwen3-style model, 12 layers, 85-token RL vocabulary, BF16 pretrained and supervised starting checkpoint.
- **Framework:** PyTorch 2.9.1+cu129 and Transformers 4.51.3.
- **Dataset:** 1,484 evaluation puzzles. The [upstream data pipeline](data_preprocessing/README.md) uses the [Lichess puzzle database](https://database.lichess.org/#puzzles), released under CC0. The [paired export](results/dashboard/paired.csv) uses anonymous puzzle indices.
- **Changes from upstream:** The [experiment snapshots](src/hpml/) include projection quantization, alternative gradient products and a sampler–trainer comparison probe.
- **Hardware:** One NVIDIA H100 80 GB per run, CUDA 12.9 PyTorch build.
- **Training:** Synchronous GRPO, 16 prompts × 8 responses per update, microbatch 16, prompt limit 512 tokens, response limit 1,024 tokens. AdamW learning rate 0.00001 and KL coefficient 0.001.
- **Evaluation:** Step 600, eight samples per puzzle, evaluation seed 42 and batch size 32. See [recorded settings](results/dashboard/config.json).

## 3. Baseline, Bottleneck and Optimizations

**Baseline.** BF16 forward and backward averaged [24.22 seconds per step](results/dashboard/rl.csv).

**Profiling evidence.** The [phase timings](results/dashboard/rl.csv) cover generation, the actor update and the full step. They do not distinguish compute saturation from memory bandwidth limits. The archive contains no numerical prediction recorded before these runs.

| Comparison | Change under test | Measured mean actor time | Source |
| --- | --- | ---: | --- |
| BF16 baseline | BF16 forward and backward | 1.50 s | [BF16](configs/hpml/BF16.json) · [timings](results/dashboard/rl.csv) |
| Mixed | NVFP4 forward with BF16 backward | 1.62 s | [Mixed](configs/hpml/Mixed.json) · [timings](results/dashboard/rl.csv) |
| FP4 | NVFP4 forward and simulated FP4 backward with round-to-nearest | 10.07 s | [FP4](configs/hpml/FP4.json) · [timings](results/dashboard/rl.csv) |

Precision labels cover projection products. The full-arm [training probe](src/hpml/klprobe.py) records the two FP4 gradient products separately from the default backward field in evaluation metadata.

## 4. Results Summary

| Metric | BF16 baseline | Mixed | FP4 | FP4 minus BF16 | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Pass@8 | 47.98% | 45.49% | 46.23% | −1.75 pp | [Validation](results/dashboard/validation.csv) |
| Puzzles solved | 712 | 675 | 686 | −26 | [Paired outcomes](results/dashboard/paired.csv) |
| Mean step time (s) | 24.22 | 28.01 | 36.20 | +11.98 | [Steps](results/dashboard/rl.csv) |
| Median step time (s) | 24.11 | 27.45 | 34.02 | +9.91 | [Steps](results/dashboard/rl.csv) |
| Throughput (responses/s) | 5.29 | 4.57 | 3.54 | −1.75 | [Steps](results/dashboard/rl.csv) |
| Generation (s) | 22.22 | 25.93 | 25.65 | +3.43 | [Steps](results/dashboard/rl.csv) |
| Actor update (s) | 1.50 | 1.62 | 10.07 | +8.57 | [Steps](results/dashboard/rl.csv) |
| Peak allocated memory (GiB) | 16.08 | 17.04 | 16.80 | +0.72 | [Steps](results/dashboard/rl.csv) |

**Measurement method.** One run per setting, steps 1–600 inclusive, with no warm-up exclusion. The table uses trainer wall times. The export does not specify independent CUDA synchronization at phase boundaries. Throughput divides all generated responses by total step time. The dashboard plots block means of per-step rates. Peak memory is the maximum recorded PyTorch allocation. Changes use unrounded values.

**Headline measurements.** The FP4 run averaged [36.20 seconds per step](results/dashboard/rl.csv) and solved [686 puzzles](results/dashboard/paired.csv), compared with 24.22 seconds and 712 solves for BF16.

## 5. Repository Structure

```text
.
├── README.md
├── UPSTREAM_README.md
├── requirements.txt
├── configs/hpml/          Run settings
├── scripts/              Record verification and training utilities
├── src/hpml/             Experiment source snapshots
├── data_preprocessing/   Chess data preparation
├── llm_tokens/           Tokenization and projection precision
├── pretraining/          Pretraining pipeline
├── sft/                  Supervised fine-tuning
├── rl/                   RL pipeline and its license
└── results/dashboard/    Training logs, validation and figures
```

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/mom-3/e2e-nvfp4-at-scale.git
cd e2e-nvfp4-at-scale
python3 -m venv .venv
source .venv/bin/activate
```

The record check requires Python 3.10+ and the standard library. The [requirements file](requirements.txt) pins the recorded framework versions. Full training also depends on the worker environment and original checkpoint.

### 6.2 Data

The clone includes the [1,800 step records](results/dashboard/rl.csv), [paired solves](results/dashboard/paired.csv) and [validation metrics](results/dashboard/validation.csv). For the original training data, follow the [upstream preparation instructions](data_preprocessing/README.md).

### 6.3 Baseline and Optimized Runs

The [configuration summaries](configs/hpml/) document the three measured runs. The [upstream pipeline](UPSTREAM_README.md) covers pretraining, SFT and RL. The experiment snapshots retain worker-specific dependencies and paths. The public record check does not launch new training runs.

### 6.4 Evaluation

```bash
python3 scripts/verify_records.py
```

The check sums binary outcomes over the common puzzle indices and compares each fraction with the independently exported Pass@8 value to within 1e-10. That tolerance applies to transcription consistency only.

### 6.5 Profiling

The [probe](src/hpml/klprobe.py) records the trainer timing dictionary and maximum allocated memory. The [step plot](results/dashboard/step_s.svg) shows consecutive blocks of 20 updates. The CSV preserves the individual measurements.

### 6.6 Quickstart: Headline Result

From the repository root, run `python3 scripts/verify_records.py`. A CPU replay took under one second after cloning. No checkpoint is needed for that check. The exact training checkpoint is unavailable in this repository.

## 7. Experiment Tracking

- **Dashboard:** [Public experiment records](https://github.com/mom-3/e2e-nvfp4-at-scale/tree/main/results/dashboard)
- **Platform:** Static GitHub export
- **Run labels:** `BF16` for the baseline, `Mixed` for forward-only quantization and `FP4` for full projection quantization
- **Saved view:** [Comparison and curves](results/dashboard/README.md). The pretraining curves use separate runs. GPU utilization was unavailable in these logs.

## 8. Correctness, Trade-offs and Observations

**Correctness check.** The [vocabulary probe](results/dashboard/rl.csv) recorded zero mismatches within each run. The check compares sampler and trainer at the same policy version. It does not establish equivalence between precision settings.

- **Quality:** [Paired puzzle outcomes](results/dashboard/paired.csv) count a puzzle as solved if any of eight attempts succeeds. No task-level noninferiority margin was recorded.
- **Timing:** The [phase records](results/dashboard/rl.csv) show 8.57 additional seconds per actor update and 3.43 additional seconds per generation phase for FP4 versus BF16.
- **Scope:** These H100 measurements cover simulated four-bit arithmetic. The comparison has one training run per setting.

Blue represents BF16, orange represents Mixed and green represents FP4.

![Training time in seconds per step](results/dashboard/step_s.svg)
![Training reward](results/dashboard/reward.svg)

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| ChatGPT and Codex | Slide drafting, performance interpretation, charts, data extraction, document formatting and verification code | Presentation, speaker notes, report drafts, README, results/dashboard and scripts/verify_records.py | The record check compared paired solves with validation metrics. Slides were rendered and visually reviewed. |
| Gemini tutor | Presentation organization and discussion of experimental results | Presentation outline and scaling comparison | Scaling figures and matched runs were checked against project records. |

## 10. License and Citation

The [RL license](rl/LICENSE) covers the RL component. No repository-wide license has been declared. See the [upstream documentation](UPSTREAM_README.md) for attribution and the [Lichess database](https://database.lichess.org/) for source data terms.

```bibtex
@misc{team52026hpml,
  title = {Four-bit Matrix Products in Chess Reinforcement Learning},
  author = {Zhang, Hongfei},
  year = {2026},
  note = {HPML Fall 2026 Final Project, Columbia University},
  url = {https://github.com/mom-3/e2e-nvfp4-at-scale}
}
```

**Contact:** [Open a GitHub issue](https://github.com/mom-3/e2e-nvfp4-at-scale/issues).
