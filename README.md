# HPML Final Project: Can we train a chess policy with four-bit matrix products?

**Hongfei Zhang** · Columbia University · COMS 6998 · Fall 2026

[Figures and measurements](results/dashboard/) · [Run the checks](#6-how-to-reproduce) · [Research notes](docs/) · [Upstream project](docs/upstream/UPSTREAM_README.md)

## 1. Problem Statement

A chess policy generates solutions one move at a time. During training, the learner scores whole batches of solutions. What happens if the two copies of the policy use different numerical precision? And once they agree, can we use four bits for the backward pass too?

### The same weights can give different token probabilities

| NVFP4 sampler, BF16 trainer | Sampler and trainer use matching precision |
|:---:|:---:|
| ![The reward drops sharply in the first 25 updates and stays near zero.](results/figures/mismatch.png) | ![Training reward rises in both matched runs. Blue is BF16 and green is NVFP4.](results/figures/aligned.png) |
| Reward fell from **9.53%** in the first 10 updates to **0.36%** in the last 100. | The NVFP4 run recorded **zero mismatches across 31,101,489 token positions**. |

The left plot shows a 10-update moving average. The right uses up to 25 updates and counts completed updates before sampling. The vertical scales differ. Both plots show training reward, the fraction of successful responses. Pass@8 below counts a puzzle once if any of eight attempts succeeds.

[Reward series](results/dashboard/forward.csv) · [Token checks](results/dashboard/rl.csv) · [Mismatch run](results/stage2_async_lag/50m_mismatch_lag0/metrics.jsonl)

### Four-bit backward in pretraining and RL

<img src="results/figures/backward.png" width="760" alt="With the NVFP4 forward pass held fixed, validation loss at step 1,024 is 0.8312 with BF16 backward and 0.8462 with FP4 backward.">

The [pretraining pair](results/dashboard/pretraining.csv) started from the same initialization and used the same examples. With NVFP4 forward fixed, FP4 backward finished **1.80% higher in validation loss**.

The [RL comparison](results/dashboard/paired.csv) started from a supervised checkpoint and changed **both** forward and backward precision. After 600 updates, BF16 solved 712 puzzles and FP4 solved 686. The net difference of 26 hides 220 puzzles where only one run succeeded.

| 1,484 puzzles | FP4 solved | FP4 missed |
| --- | ---: | ---: |
| **BF16 solved** | 589 | 123 |
| **BF16 missed** | 97 | 675 |

### How much faster would FP4 need to be?

| Loss at a fixed token count | Model size at a fixed compute budget |
|:---:|:---:|
| ![Held-out loss for 44 checkpoints at 5M, 10M, 20M and 50M parameters.](results/figures/scaling.png) | ![Solid BF16 and dashed NVFP4 fits at three compute budgets. Stars mark fitted minima.](results/figures/isoflops.png) |

Both families used **BF16 backward** in this scaling study. The [pooled fit](results/audit3/common_fit_45997_45998.json) estimates an effective parameter ratio of **0.779**. At equal token counts the fitted loss for a 50M NVFP4 model matches that of a roughly 39M BF16 model.

<img src="results/figures/frontier.png" width="485" alt="Minimum fitted loss at equal compute and under an assumed 1.59 times throughput scenario.">

**1 ÷ 0.779 ≈ 1.28×** is the fitted break-even throughput when model size and token count can vary. The dashed line illustrates an assumed 1.59× throughput. Neither number measures native FP4 speed on the H100. The [training measurements](#4-results-summary) below use simulation.

[Scaling plot source](scripts/plot_fig1_chinchilla.py) · [Common holdout records](results/audit3/) · [Experiment notes](docs/research/PROJECT_FINDINGS_AND_OBSERVATIONS.md)

---

## Team Information

COMS 6998 High Performance Machine Learning · Columbia University · Fall 2026 · Dr. Kaoutar El Maghraoui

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

## 5. Repository Structure

| Path | Contents |
| --- | --- |
| [docs/](docs/) | Research notes, experiment reports and upstream instructions |
| [results/figures/](results/figures/) | Plots from the final presentation |
| [results/dashboard/](results/dashboard/) | Per-step measurements, paired outcomes and validation records |
| [configs/hpml/](configs/hpml/) · [src/hpml/](src/hpml/) | Run settings, gradient products and the token comparison probe |
| [scripts/](scripts/) | Verification and training utilities |
| [data_preprocessing/](data_preprocessing/) · [llm_tokens/](llm_tokens/) | Chess data preparation and tokenization |
| [pretraining/](pretraining/) · [sft/](sft/) · [rl/](rl/) | Training stages |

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

The [configuration summaries](configs/hpml/) document the three measured runs. The [upstream pipeline](docs/upstream/UPSTREAM_README.md) covers pretraining, SFT and RL. The experiment snapshots retain worker-specific dependencies and paths. The public record check does not launch new training runs.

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

- **Token agreement.** The [probe](src/hpml/klprobe.py) compares the sampler and trainer at the same policy version within each run. The [step records](results/dashboard/rl.csv) report zero vocabulary differences in the three matched runs.
- **Puzzle quality.** With BF16 backward fixed, the [forward comparison](results/dashboard/validation.csv) gave 47.98% Pass@8 for BF16 and 45.49% for NVFP4. No task-level noninferiority margin was recorded.
- **Timing.** The simulated FP4 actor update took [8.57 seconds longer per step](results/dashboard/rl.csv). The full step took 11.98 seconds longer. There was one training run per setting.

![Seconds per step over 600 updates. Blue represents BF16, orange represents Mixed and green represents FP4.](results/dashboard/step_s.svg)

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| ChatGPT and Codex | Slide drafting, performance interpretation, charts, data extraction, document formatting and verification code | Presentation, speaker notes, report drafts, README, results/dashboard and scripts/verify_records.py | The record check compared paired solves with validation metrics. Slides were rendered and visually reviewed. |
| Gemini tutor | Presentation organization and discussion of experimental results | Presentation outline and scaling comparison | Scaling figures and matched runs were checked against project records. |

## 10. License and Citation

The [RL license](rl/LICENSE) covers the RL component. No repository-wide license has been declared. See the [upstream documentation](docs/upstream/UPSTREAM_README.md) for attribution and the [Lichess database](https://database.lichess.org/) for source data terms.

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
