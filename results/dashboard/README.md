# Team5 · Experiment records

[Weights & Biases](https://wandb.ai/johnzhang2366-columbia-university/team5-hpml-chess-fp4) · [FP4](https://wandb.ai/johnzhang2366-columbia-university/team5-hpml-chess-fp4/runs/t5c02d7b03c57093) · [Mixed](https://wandb.ai/johnzhang2366-columbia-university/team5-hpml-chess-fp4/runs/t594e5ee491221b0) · [BF16](https://wandb.ai/johnzhang2366-columbia-university/team5-hpml-chess-fp4/runs/t583efab6c1d5515)

Filter by the `report` tag and compare updates 1–600. Mixed and FP4 continue to update 900. Use `timing/step_s` for training time. W&B runtime measures the import.

The [run index](wandb-runs.csv) includes training histories, evaluations and diagnostic records. Eight histories in `stage2-history` link to their separate evaluation records. A single endpoint uses index 0 when no step was imported.

[Presentation figures](../figures/) · [Sampler comparison data](forward.csv) · [Pretraining fit](../audit3/common_fit_45997_45998.json)

50M Qwen3 chess model. The RL baseline uses W16A16G16 with BF16 forward and backward. Mixed uses NVFP4 forward with BF16 backward. FP4 uses simulated W4A4G4. Each run uses one H100 80 GB, 16 prompts × 8 responses, microbatch 16, prompt limit 512 and response limit 1,024. Synchronous GRPO, AdamW learning rate 1e-5, KL coefficient 0.001. PyTorch 2.9.1+cu129 and Transformers 4.51.3.

[Configuration](config.json) · [RL steps](rl.csv) · [Validation](validation.csv) · [Paired solves](paired.csv) · [Pretraining](pretraining.csv)

## RL steps 1–600

Mean times in seconds, maximum logged peak memory and puzzle counts at step 600. Evaluation uses 1,484 puzzles, eight samples, batch 32 and evaluation seed 42.

|Run|Generation|Actor|Step|Peak GiB|Solved|
|---|---:|---:|---:|---:|---:|
|BF16|22.22|1.5|24.22|16.08|712|
|Mixed|25.93|1.62|28.01|17.04|675|
|FP4|25.65|10.07|36.2|16.8|686|

Blue represents BF16. Green represents FP4 and orange represents Mixed. The RL charts use non-overlapping blocks of 20 updates. Throughput uses 128 responses per full step divided by elapsed step time.

### Training reward

![Training reward](reward.svg)

### Seconds per step

![Seconds per step](step_s.svg)

### Logged peak memory in GiB

![Logged peak memory in GiB](peak_gib.svg)

### Responses per second

![Responses per second](responses_per_s.svg)

## Separate pretraining runs

Both use NVFP4 forward. Colors indicate backward precision. The plots use logged steps only.

### Pretraining cross-entropy

![Pretraining cross-entropy](train.svg)

### Validation cross-entropy

![Validation cross-entropy](val.svg)

GPU utilization is unavailable in these logs. This export covers three RL runs through step 600 and two pretraining runs. It excludes other experiments.
