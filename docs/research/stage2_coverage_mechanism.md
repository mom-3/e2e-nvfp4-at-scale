# Why policy lag broadens eight-draw coverage in 50M chess GRPO

**High lag changes where successful draws go.** On B3–B4, NVFP4 at lag 64 reached 219 of 555 puzzles in eight tries, against 171 at lag 0. At least 48 puzzles therefore had a recorded success only in the lag-64 arm of this comparison. Their identities and SFT outcomes are unknown. The strongest evidence about mechanism comes from training. At the same win count, the high-lag sampler succeeds on more prompts, leaving more prompts with both successful and unsuccessful solutions for GRPO to learn from. The difference in coverage grows late in training. PPO clipping and proximity to SFT track this redistribution, but the sweep does not isolate either as its cause.

## What SFT already covered

A search of the repository, 812 GCS object names (the all-versions listing returned the same 812), and 45 project runs on W&B found **no matched eight-draw held-out evaluation** for the December 8 SFT checkpoint. Its step-zero evaluation sampled one answer each on 267 B3 and 287 B4 puzzles, with 26 and 14 successes. Six native NVFP4 arms even printed the same ten step-zero move sequences. Treating those observed tier means as exact, independent draws per puzzle could give expected SFT eight-draw coverage anywhere from **7.22% to 44.04%**, depending on the distribution of difficulty within tiers. This illustrative range contains both RL endpoints. Older eight-draw receipts use different SFT checkpoints. For example, the two earlier NVFP4 recipes covered **196→208→200** and **120→153→157** puzzles at SFT→lag 0→lag 64 after 160 updates. An older BF16 run gave **191→166→183**, a concrete example of partial recovery of SFT coverage. The current checkpoint needs its own baseline. [Search and checkpoint inventory](../../results/forensics/stage2_mechanism/baseline_inventory.json) · [Historical receipts](../../results/forensics/stage2_mechanism/historical_baselines.csv)

**There is a matched eight-draw SFT baseline on the training distribution.** Lag 64 samples the original SFT at updates 1–65 inclusive. Comparing these groups with the last 100 updates gives the following counts. Early and late windows draw different prompts. [Training windows](../../results/forensics/stage2_mechanism/training_windows.csv)

| Native NVFP4 sampler | Groups | Successful draws | Groups covered | Pass@1 | Pass@8 | Wins per covered group |
|---|---:|---:|---:|---:|---:|---:|
| Frozen SFT | 1,040 | 1,782 | 691 | 21.42% | 66.44% | 2.58 |
| Lag 0, final 100 | 1,600 | 3,919 | 1,003 | 30.62% | 62.69% | 3.91 |
| Lag 64, final 100 | 1,600 | 3,834 | 1,112 | 29.95% | 69.50% | 3.45 |

Both policies improve single-draw reward and earn more repeats than SFT. Low lag concentrates those gains enough to lose sampled training coverage. High lag retains breadth while still learning. Held-out discovery above SFT remains open.

## Where the benchmark gain comes from

Each cell gives **pass@8 (%) / mean wins per covered puzzle**, from eight draws on every puzzle. Lag 0 is the native Stage 1 control. NVFP4 lag 32 used terminal evaluation batch size 32, and most other receipts omit this field. All run-level contrasts come from a single training seed. The terminal benchmark includes one more B4 puzzle than the online evaluator. [Exact tier counts and pass@1 for every cell](../../results/forensics/stage2_lag/endpoint_counts.csv) · [Evaluation audit](stage2_subadditive_forensics.md)

| Precision | Lag | B1 | B2 | B3 | B4 | B5 | B3–B4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVFP4 | 0 | 83.23 / 4.49 | 63.21 / 3.81 | 43.82 / 2.82 | 18.75 / 1.69 | 7.19 / 1.48 | 30.81 / 2.46 |
| NVFP4 | 2 | 82.90 / 4.57 | 64.55 / 3.76 | 42.32 / 2.89 | 18.40 / 1.60 | 6.88 / 1.45 | 29.91 / 2.48 |
| NVFP4 | 4 | 84.19 / 4.43 | 66.89 / 3.55 | 46.07 / 2.82 | 18.75 / 1.67 | 9.38 / 1.53 | 31.89 / 2.47 |
| NVFP4 | 8 | 84.19 / 4.77 | 64.88 / 3.73 | 48.31 / 2.66 | 21.88 / 1.49 | 5.31 / 1.59 | 34.59 / 2.28 |
| NVFP4 | 16 | 84.19 / 4.73 | 69.57 / 3.72 | 47.19 / 2.71 | 20.49 / 1.76 | 7.50 / 1.79 | 33.33 / 2.41 |
| NVFP4 | 32 | 84.52 / 4.32 | 69.23 / 3.36 | 50.19 / 2.27 | 24.65 / 1.58 | 7.50 / 1.33 | 36.94 / 2.03 |
| NVFP4 | 64 | 85.16 / 4.18 | 73.58 / 3.12 | 53.18 / 2.44 | 26.74 / 1.44 | 10.00 / 1.41 | 39.46 / 2.09 |
| BF16 | 0 | 82.58 / 5.53 | 72.58 / 4.31 | 51.69 / 3.27 | 24.31 / 2.44 | 9.69 / 1.77 | 37.48 / 2.99 |
| BF16 | 2 | 83.87 / 5.63 | 73.58 / 4.42 | 48.31 / 3.29 | 25.35 / 2.19 | 9.38 / 1.87 | 36.40 / 2.89 |
| BF16 | 4 | 85.48 / 5.46 | 74.58 / 4.23 | 47.19 / 3.43 | 27.43 / 2.15 | 8.12 / 1.85 | 36.94 / 2.94 |
| BF16 | 8 | 83.87 / 5.54 | 70.23 / 4.46 | 46.82 / 3.29 | 25.69 / 2.23 | 9.38 / 1.97 | 35.86 / 2.89 |
| BF16 | 16 | 79.35 / 4.66 | 60.20 / 3.89 | 42.32 / 2.86 | 19.79 / 2.02 | 7.50 / 1.29 | 30.63 / 2.58 |
| BF16 | 32 | 83.55 / 4.29 | 63.55 / 3.66 | 40.82 / 2.89 | 26.04 / 1.81 | 6.88 / 1.68 | 33.15 / 2.45 |
| BF16 | 64 | 82.58 / 4.55 | 70.23 / 3.70 | 43.82 / 2.78 | 25.35 / 1.71 | 10.00 / 1.53 | 34.23 / 2.37 |

NVFP4 at lag 64 covered more puzzles in **all five tiers**, even as overall wins fell from 2,334 to 2,293. B3 and B4 contributed 25 and 23 additional covered puzzles. BF16 also rebounded at high lag. From 16→32→64 it recorded **438→451→450** B3–B4 wins across **170→184→190** puzzles. B4 supplied 16 of the net 20 additional puzzles from 16 to 64. Broader coverage with fewer repeat successes occurs in both precisions.

## A. Does lag limit sharpening?

**The distribution of the learning signal changes even at equal reward.** In NVFP4’s final 100 updates, lag 0→64 reduced eight-for-eight training groups from **94 to 29** and zero-for-eight groups from **597 to 488**. Mixed groups rose from **909 to 1,083 of 1,600**. Although total wins fell by 85, **positive-advantage solutions rose from 3,167 to 3,602**. A win in an eight-for-eight group has zero GRPO advantage. This gives a specific route by which the high-lag sampler can keep partially solved prompts contributing to learning. Token lengths, ratios and gradients determine the eventual weight update. [Reconstructed GRPO counts](../../results/forensics/stage2_mechanism/training_credit.csv) · [Advantage calculation](../../rl/verl/trainer/ppo/core_algos.py#L217)

Matching batches within 100-update windows on their **exact number of wins**, and weighting each shared stratum by the smaller arm count, leaves 55 batches’ worth of common support per NVFP4 arm and 53 per BF16 arm in the final 100. At **39.07 wins per 128 draws** in both arms, NVFP4 lag 0 and 64 covered **9.94 and 11.28 prompts per 16**. BF16 gives **9.99 and 11.33** at **43.36 wins**. Conditioning on observed reward describes how wins are allocated. It cannot establish mediation. [Equal-win tests, including wider strata](../../results/forensics/stage2_mechanism/equal_win_contrasts.csv)

NVFP4’s final-100 reference penalty decreases at every tested lag, from **0.1464 to 0.0408**. The explicit KL coefficient stayed **0.001** throughout. The metric averages a capped, sampled learner/reference penalty over behavior actions and visited positions. On 96 fixed positions with the recovered NVFP4 lag-2 learner at step 400, its exact learner-to-SFT KL was **0.2463**. Holding both models fixed and changing only the action distribution moved the expected logged penalty from **0.2202** for the current cached sampler to **0.2385** for the 50-update-old sampler and **0.6244** for SFT. A 3.59-fold smaller training scalar therefore cannot be read as a 3.59-fold distance between the endpoint policies and SFT. On the same prefixes, fitting a single temperature to the SFT rollout logits explained only **9.1%** of the step-400 policy KL, and **25/96** most likely tokens changed. Low-lag learning also changes token preferences. [Controlled reference-KL replay](../../results/forensics/stage2_mechanism/reference_kl_replay.csv) · [Temperature fit](../../results/forensics/stage2_mechanism/temperature_replay.csv)

The consoles preserved a small direct diversity check. Across six late one-draw validations of the **same ten prompts**, NVFP4 lag 0/32/64 produced **27/32/31** distinct legal first moves, summed across prompts. The same-move collision fractions among pairs of legal draws were **26/92, 26/105 and 27/97**. In this panel, late lag 64 solved B3 puzzle `3u9dk`, also solved on its single SFT draw, and B4 puzzle `3uNKT`, missed on its SFT draw and also solved at lag 0. The panel shows sampled turnover. Its collision rates across evolving checkpoints provide little evidence for a large increase in fixed-prompt first-move diversity. [Puzzle IDs](../../results/forensics/stage2_mechanism/scheduled_prompt_ids.csv) · [Recovered moves](../../results/forensics/stage2_mechanism/scheduled_prompt_panel.csv) · [Collision counts](../../results/forensics/stage2_mechanism/scheduled_prompt_diversity.csv)

## B. Does clipping selectively suppress successful moves?

Within each microbatch, the ordinary PPO counter combines **positive advantage with ratio >1.2** and **negative advantage with ratio <0.8**. The counter named `pg_clipfrac_lower` instead measures the separate dual cap, **negative advantage with ratio >3**. Production logs do not split the ordinary counter by sign. NVFP4’s whole-run active fraction rose from **3.305% at lag 0 to 4.693% at 32 and 4.641% at 64**. Coverage increased by 14 puzzles from 32 to 64 with nearly identical clipping. BF16’s final-100 clipping fell **2.689%→1.730%** between those lags while coverage also rose. NVFP4’s final-100 gradient norm rose **0.0628→0.1004** at lag 0→64. A further complication is that only mixed-reward groups can contribute to this clip counter, and lag 64 supplies more of them. Greater clipping alone does not establish stronger suppression among eligible tokens. [PPO loss and counters](../../rl/verl/trainer/ppo/core_algos.py#L1392) · [Production diagnostics](../../results/forensics/stage2_lag/training_signals.csv)

A controlled move-choice test shows how W4A4 can preserve alternatives. For each of 16 held-out B3/B4 positions we supplied the correct first-move prefix, rewarded its target destination token, and integrated exactly over groups of eight independent draws. With actual lag-2 checkpoints, the step-400 NVFP4 learner and a cached sampler from step 350 yielded **2.69% of positive-advantage actions** at the upper clip versus **40.11% of negative-advantage actions** at the lower clip. Even at age zero these rates were **2.67% and 25.19%**. Switching only activations to BF16 gave **0% and 4.24%** at age 50. On this decision the ordinary clip more frequently stops further suppression of alternatives whose probability has already fallen. By unclipped gradient coefficient mass (absolute advantage times ratio), the age-50 difference shrank to **10.31% positive versus 14.10% negative** removed. Each puzzle supplied one teacher-forced destination with binary token credit. [Exact signed-action calculation](../../results/forensics/stage2_mechanism/destination_clipping.csv) · [Both ratio tails on all 96 positions](../../results/forensics/stage2_mechanism/benchmark_ratio_tails.csv)

**Scoring actual rewarded continuations changes the result.** We sampled eight continuations for each of four one-move training puzzles from recovered NVFP4 version 348 and rescored the same 6,759 valid tokens at learner ages 0, 2 and 50. The ordinary clip rates among positive/negative tokens were **4.41%/6.14%, 5.88%/6.51%, and 6.85%/6.82%**. At age 50, nearly identical rates removed **11.08% of positive versus 4.35% of negative** unclipped coefficient mass. Just **1 of 461** active clips occurred after the first closing thought marker. The BF16 control at age 50 gave **0.82%/0.83%**. This CPU pilot capped responses at 256 tokens versus 1,024 in training. **22/24 NVFP4 failures** reached the cap without a stop, compared with **0/8 wins**. The winning trajectories accounted for only 817 eligible tokens versus 5,942 on failures. The destination and continuation tests establish that sign, token location and weighting all matter. Neither identifies the production sign split or a causal clipping effect on pass@8. [Signed counts, cap rates and coefficient mass by puzzle](../../results/forensics/stage2_mechanism/signed_clipping.csv) · [Sampling and scoring code](../../scripts/forensics/stage2_mechanism_clipping.py)

## C. When do the runs separate?

Each entry below is **NVFP4 lag 64 minus lag 0** at the same learner update. Positive NLL means the behavior sampler assigned lower average probability to its realized tokens. The training prompt-length minimum, mean and maximum match between these arms at all 600 updates. [Clock-aligned comparisons](../../results/forensics/stage2_mechanism/clock_alignment.csv)

| Updates | Training reward, pp | Training pass@8, pp | Wins per covered group | Sampled NLL, nats | Sampled reference penalty |
|---|---:|---:|---:|---:|---:|
| 1–65, frozen SFT behavior at lag 64 | −3.44 | +0.87 | −0.45 | +0.0248 | −0.0057 |
| 66–200 | −6.05 | −0.37 | −0.71 | +0.0561 | −0.0249 |
| 201–400 | −3.04 | +4.25 | −0.59 | +0.0512 | −0.0584 |
| 401–600 | −0.42 | +7.09 | −0.45 | +0.0279 | −0.1006 |

At lag 64 the sampler stays on SFT through update 65, while the learner changes from the first update. Its reference penalty rose from 0.000 at update 1 to 0.026 at update 2. Fewer repeats and higher sampled NLL appear during warmup. The sustained coverage advantage appears **after update 200**. Fifteen of the next sixteen non-overlapping 25-update windows favor lag 64 on coverage. Matching **sampler versions** 401–535 across runs also gives **+7.27 pp** coverage and **−0.45** repeat wins, although this matches different prompts and calendar updates. Merely reading the low-lag curve 64 updates earlier cannot reproduce the result. A lasting effect of the initial frozen period remains possible.

The current learner’s online B3–B4 single-draw wins at steps **0/50/100/400/600** were **40/51/66/52/54** at lag 0 and **40/48/41/64/53** at lag 64, out of 554 each. Only the terminal evaluation sampled eight draws, so the onset of the held-out pass@8 difference is unresolved. [Every scheduled evaluation](../../results/forensics/stage2_lag/online_signals.csv)

![Sampled NLL, reference penalty, training reward and held-out one-draw accuracy across 600 updates for both precisions and all seven lags](../../results/forensics/stage2_mechanism/lag_timecourses.png)

## The experiments that separate the explanations

1. **Measure discovery directly.** Run the eight-draw terminal evaluator on the archived December 8 SFT first. That yields a net breadth comparison against both existing receipts. Puzzle-level attribution also requires recovered per-puzzle outcomes or a repeat of the two RL endpoints. Use matched decoding and batching, save each scored answer and puzzle ID, and repeat sampling seeds to distinguish rare existing successes from acquired ones.
2. **Separate warmup from continued lag.** Cross lag 0 versus frozen-SFT behavior for the first 65 updates with lag 0 versus 64 thereafter. Branch each pair from identical learner and optimizer states at the switch. Save periodic eight-draw benchmarks. This identifies whether early sampling alone can sustain the late breadth gain.
3. **Intervene on clipping.** At fixed lag, vary the positive and negative PPO thresholds independently. Log per-sign eligible tokens, clipped tokens and removed policy-gradient coefficient mass on the same batches. Cross these changes with the explicit KL coefficient and measure exact KL on shared prefixes. Repeat training seeds. This distinguishes selective clipping from an altered distribution of partially rewarded prompts.

The [8,400 per-update records](../../results/forensics/stage2_mechanism/training_steps.csv.gz) and [analysis scripts](../../scripts/forensics) accompany this report. The temporal analysis can regenerate the figure from the archived records with `stage2_mechanism_time.py --from-steps results/forensics/stage2_mechanism/training_steps.csv.gz`. The equal-win and frozen-logit tests run with `stage2_mechanism_tests.py`.
