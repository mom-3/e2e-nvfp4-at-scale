# HPML Final Project: E2E 4-Bit Training for Chess

**Hongfei Zhang** · Columbia University · COMS 6998 · Fall 2026

[Figures and measurements](results/dashboard/) · [Run the checks](#6-how-to-reproduce) · [Research notes](docs/) · [Upstream project](docs/upstream/UPSTREAM_README.md)

## 1. Problem Statement

A chess policy samples moves one at a time. The trainer scores complete responses in batches. What happens when they use different precision?

![Successful training responses for BF16 and NVFP4 sampler and trainer pairs over 600 GRPO updates](results/figures/reward.svg)

With an **NVFP4 sampler and BF16 trainer**, the fraction of successful responses fell from **9.53%** in the first 10 updates to **0.36%** in the final 100. With NVFP4 on both sides, the sampler and trainer agreed across [31.1 million token positions](results/dashboard/rl.csv).

All three curves use the same trailing 25-update average, using available updates at the start. [Data](results/dashboard/forward.csv) · [Plot script](scripts/plot_reward.py)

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

| Item | Link |
| --- | --- |
| GitHub repository | [mom-3/e2e-nvfp4-at-scale](https://github.com/mom-3/e2e-nvfp4-at-scale) |
| Experiment-tracking dashboard | [Weights & Biases](https://wandb.ai/johnzhang2366-columbia-university/team5-hpml-chess-fp4) · [Run index](results/dashboard/wandb-runs.csv) |
| Final report | [Team5_HPML_Final_Report.pdf](deliverables/Team5_HPML_Final_Report.pdf) |
| Final presentation | [Team5_HPML_Final_Presentation.pdf](deliverables/Team5_HPML_Final_Presentation.pdf) |

## 2. Model and Setup

- **Model:** 50M-parameter Qwen3-style model, 12 layers, 85-token RL vocabulary, BF16 pretrained and supervised starting checkpoint.
- **Framework:** PyTorch 2.9.1+cu129 and Transformers 4.51.3.
- **Dataset:** 1,484 evaluation puzzles. The [upstream data pipeline](data_preprocessing/README.md) uses the [Lichess puzzle database](https://database.lichess.org/#puzzles), released under CC0. The [paired export](results/dashboard/paired.csv) uses anonymous puzzle indices.
- **Changes from upstream:** The [experiment snapshots](src/hpml/) include projection quantization, alternative gradient products and a sampler–trainer comparison probe.
- **Hardware:** One NVIDIA H100 80 GB per run, CUDA 12.9 PyTorch build.
- **Training:** Synchronous GRPO, 16 prompts × 8 responses per update, microbatch 16, prompt limit 512 tokens, response limit 1,024 tokens. AdamW learning rate 0.00001 and KL coefficient 0.001.
- **Evaluation:** Step 600, eight samples per puzzle, evaluation seed 42 and batch size 32. See [recorded settings](results/dashboard/config.json).

## 3. Baseline, Bottleneck and Optimizations

The [BF16 baseline](configs/hpml/BF16.json) uses BF16 throughout the projection layers. [Mixed](configs/hpml/Mixed.json) switches the forward pass to NVFP4. [FP4](configs/hpml/FP4.json) also quantizes the input and weight gradient products with round-to-nearest.

The [actor update](results/dashboard/rl.csv) took 1.50 seconds in BF16 and 10.07 seconds in simulated FP4.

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

Each run used 600 updates, including startup. Throughput is total responses divided by elapsed step time. Pass@8 counts puzzles solved at least once in eight attempts. Of [1,484 puzzles](results/dashboard/paired.csv), both runs solved 589, BF16 alone solved 123 and FP4 alone solved 97.

## 5. Repository Structure

| Path | Contents |
| --- | --- |
| [deliverables/](deliverables/) | Final report and presentation PDFs |
| [docs/](docs/) | Research notes, experiment reports and upstream instructions |
| [results/figures/](results/figures/) | Reward and scaling plots |
| [results/dashboard/](results/dashboard/) | Per-step measurements, paired outcomes and validation records |
| [configs/hpml/](configs/hpml/) · [src/hpml/](src/hpml/) | Run settings, gradient products and the token comparison probe |
| [scripts/](scripts/) | Verification and training utilities |
| [data_preprocessing/](data_preprocessing/) · [llm_tokens/](llm_tokens/) | Chess data preparation and tokenization |
| [pretraining/](pretraining/) · [sft/](sft/) · [rl/](rl/) | Training stages |

## 6. How to Reproduce

Run the checks and redraw the reward plot with Python 3.10+ on CPU.

```bash
git clone https://github.com/mom-3/e2e-nvfp4-at-scale.git
cd e2e-nvfp4-at-scale
python3 scripts/verify_records.py
python3 scripts/plot_reward.py
```

These commands use the logged runs. For training, see the [upstream instructions](docs/upstream/UPSTREAM_README.md). The exact starting checkpoint and full training environment are unavailable.

## 7. Experiment Tracking

[Weights & Biases](https://wandb.ai/johnzhang2366-columbia-university/team5-hpml-chess-fp4) · [FP4](https://wandb.ai/johnzhang2366-columbia-university/team5-hpml-chess-fp4/runs/t5c02d7b03c57093) · [Mixed](https://wandb.ai/johnzhang2366-columbia-university/team5-hpml-chess-fp4/runs/t594e5ee491221b0) · [BF16](https://wandb.ai/johnzhang2366-columbia-university/team5-hpml-chess-fp4/runs/t583efab6c1d5515)

Filter by the `report` tag and compare updates 1–600. Mixed and FP4 continue to update 900. Use `timing/step_s` for training time. W&B runtime measures the import.

The [static dashboard](results/dashboard/) includes step times, peak memory, throughput, training reward and validation curves. GPU utilization was unavailable.

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| ChatGPT and Codex | Slide drafting, performance interpretation, charts, data extraction, W&B import, conversion of the slides and README into an English paper draft, formatting and verification code | Presentation, speaker notes, report drafts, README, results/dashboard and scripts/verify_records.py | The record check compared paired solves with validation metrics. Slides were rendered and visually reviewed. |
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
