# Why synchronous chess GRPO separates BF16 and NVFP4

**December 10, 2026 · Pretraining and SFT archive census, 18 synchronous Stage 1 runs, and recovered 50M Stage 2 learners**

**The high-budget 50M Stage 1 models finished at 14.01% B3–B4 for BF16 and 9.48% for NVFP4. The sampler and learner already disagree before the first update.** On that update, the NVFP4 learner assigns different probabilities to actions its own rollout just sampled. The behavior-to-learner k3 is **0.01757 nats/token**, versus **0.00006871** for BF16. In an independent frozen-checkpoint replay, keeping NVFP4 weights and switching only activations to BF16 reduced exact cached-to-full KL from **0.03453 to 0.0001195** on the 50M NVFP4 SFT. On a fresh chess batch, replacing the recorded behavior probability with a same-forward denominator changed the NVFP4 gradient direction to cosine **0.688** with the original. The BF16 control gave **0.9993**. This establishes an effect on the learning signal. Its contribution to final reward requires a training intervention.

**Equal master-weight movement produced very different deployed updates.** Over two 50-update intervals, FP32 projection displacement was **0.42954 for NVFP4 and 0.43012 for BF16**, within 0.14%. Forward-weight displacement was **8.8944 versus 0.7865**. Its cosine with the master displacement was **0.05482 versus 0.54672**. The comparisons use NV steps 350→400 and BF steps 550→600, the 50-update intervals available from their saved checkpoints.

**The saved production weights show that update geometry changes with the time horizon.** In 50M NVFP4 lag-2 GRPO, optimizer update 350 changed **0.01831%** of signed FP4 codes. The decoded update was **108.50×** as large as the FP32 master step with a cosine of **0.01055**. Its component along the intended step was **1.145×** that step. Across the SFT→350 interval the corresponding figures were **1.653%**, **11.11×**, **0.1008** and **1.120×**. The median normalized effective rank of the decoded change rose from **0.112 for one step to 0.889 cumulatively**. The model accumulates a broad, directed adaptation alongside large changes in other directions. The saved optimizer moments reproduce the master update. At updates 350 and 400, the component of the native step along the negative Adam first moment was **1.195× and 1.227×** the master step’s component along that same direction. [Recovered learner measurements](#what-the-real-grpo-learners-did)

**Activation precision also changes how real optimizer updates reach the policy.** On 16 fixed chess positions, the exact same production masters at updates 348 and 350 gave full-vocabulary KL **0.11005** with native activations and **0.000354** with BF16 activations, holding the full scorer and NVFP4 weights fixed. At updates 398→400 the effect repeated, **0.03887 versus 0.0002473**. Native KL was larger on all 16 puzzles in both intervals. Repeating the test with BF16 **weights** still gave **439× and 376×** larger KL under NVFP4 activations. Over the entire SFT→350 and SFT→400 intervals the probability changes under the two activation settings had cosines **0.879 and 0.870**. On these positions, a coherent adaptation accumulates even though the local changes are unusually large and sensitive to activation rounding. [Frozen learner comparisons](#the-saved-learners-in-probability-space)

**A small forward perturbation can alter chess predictions even when the reward gradient is zero.** In a separate 20M pilot all 20,542,464 parameters changed by pure AdamW decay. It changed 10/96 held-out top tokens with native NVFP4 activations and 1/96 with BF16 activations, holding NVFP4 weights fixed. Neither 50M Stage 1 run had an entire zero-advantage minibatch in 600 updates. The experiment isolates sensitivity to perturbation. It does not establish decay as the cause of the 50M deficit.

**Provenance sets the limit on the conclusion.** All 18 Stage 1 VMs were deleted, and the worker omitted their learners from its uploads. Stage 1 displacement has a log-derived upper bound, while Stage 2 weight measurements below come directly from saved lag-2 production learners. The stages use different code revisions and training histories. At 50M, the logs bound the original Stage 1 projection displacement to **at most 17.3% of its initial NVFP4 weight reconstruction error**. [Historical bounds](#what-the-historical-logs-prove-about-the-missing-weights)

Pretraining and SFT optimize externally supplied token labels. GRPO uses the policy’s own sampled tokens as both exploration and training data, and explicitly divides by the probability under the sampler. That introduces a numerical dependency absent from supervised loss. The high-budget NVFP4 SFTs also crossed 36.7–39.9% of their codes during SFT, whereas the historical RL optimizer had a much smaller movement budget. Together these observations explain how a supervised match can coexist with an RL deficit. They leave open how much reward is recoverable with a different implementation. In an earlier 160-step recipe, NVFP4 actually gained **3.36 points** B3–B4 versus **1.51** for BF16 despite starting with much larger sampler–learner disagreement. That counterexample makes a universal ceiling particularly difficult to defend.

## The observed effect and its denominator

The final evaluation sampled eight answers per puzzle on 310 B1, 299 B2, 267 B3, 288 B4 and 320 B5 puzzles. Pass@1 is the fraction of all eight draws that succeeded. Pass@8 is the fraction of puzzles with at least one success. The online curve used one draw and prompt filtering, retaining 267 B3 and **287** B4. I reconstructed its integer hits from console rounding. In the tables, B34 denotes the puzzle-weighted B3–B4 union.

At 50M, BF16 recorded **622/4,440** successful B34 draws and NVFP4 **421/4,440**. Across all tiers the counts were **3,028/11,872** and **2,334/11,872**. The starting B34 comparison was only **38/554 versus 40/554**. Those counts allow appreciable uncertainty about initial capability. The usual descriptive Wilson intervals are 5.04–9.27% and 5.35–9.68% under an independent-puzzle sampling model. Neither a shared seed nor overlapping intervals establish equivalence. The endpoint comparison uses the same benchmark puzzles, with repeated draws clustered by puzzle and one training seed per condition. The archives do not retain the puzzle-level pairs needed for a paired bootstrap.

I bounded the missing pairing information by solving an integer program separately for each tier. An unknown 9×9 table counts puzzles on which BF16 won i of eight times and NVFP4 won j times. The table must reproduce both systems’ exact wins and coverage. Minimizing and maximizing Σ(i−j)² over all feasible tables gives **0.274–1.780 percentage points** for the empirical paired B34 standard error. Even the widest approximate 95% puzzle-level Wald interval is **+1.04 to +8.02 points**. Overall it is **+2.81 to +8.88 points**. This treats puzzles as independent draws and covers a hypothetical population with this puzzle mix. Training-seed variability remains unknown. [Marginal constraints and bounds](../../results/forensics/paired_bounds.json)

![Online B3–B4 success and pre-update policy mismatch by scale](../../results/forensics/training.png)

At update 100 the online scores were **11.73% BF16 and 11.91% NVFP4**. At 600 they were **13.36% and 9.75%**. BF16 also dips around steps 150–250. NVFP4 can reach BF16's early score and subsequently lose it. This shape motivates tests of sustained improvement and retention as well as discovery. The final eight-sample evaluation is a separate observation.

<!-- all -->

| SFT parent | PT loss | steps | initial B34 % | final B34 @1 % | B34 @8 % | all @1 % | all @8 % | train reward | behavior k3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10m_0.92B_bf16 | 0.6959 | 1000 | 0 | 0.8108 | 1.982 | 1.474 | 3.841 | 0.01629 | 8.27e-05 |
| 10m_0.92B_nvfp4 | 0.689 | 1000 | 0.722 | 1.599 | 6.306 | 4.085 | 13.21 | 0.04887 | 0.02166 |
| 10m_2.76B_nvfp4 | 0.6167 | 1000 | 1.083 | 1.959 | 8.108 | 4.751 | 15.97 | 0.07393 | 0.02911 |
| 10m_2.7B_bf16 | 0.6214 | 1000 | 0.361 | 3.063 | 10.99 | 7.699 | 20.82 | 0.0795 | 0.0001189 |
| 10m_9.2B_bf16 | 0.5765 | 1000 | 1.444 | 4.775 | 17.84 | 10.94 | 28.37 | 0.1444 | 0.0001413 |
| 10m_9.2B_nvfp4 | 0.5885 | 1000 | 2.166 | 2.095 | 9.189 | 4.852 | 15.97 | 0.07435 | 0.0335 |
| 20m_1.1B_nvfp4 | 0.6443 | 800 | 2.347 | 2.072 | 8.288 | 5.121 | 16.31 | 0.0768 | 0.01718 |
| 20m_1.6B_bf16 | 0.6297 | 800 | 1.264 | 2.703 | 9.189 | 8.095 | 22.04 | 0.08577 | 9.52e-05 |
| 20m_11B_bf16 | 0.5512 | 800 | 0.5415 | 5.608 | 19.82 | 12.43 | 30.86 | 0.1497 | 0.0001234 |
| 20m_11B_nvfp4 | 0.5571 | 800 | 1.444 | 2.207 | 7.748 | 4.49 | 15.16 | 0.06851 | 0.02654 |
| 20m_2.6B_bf16 | 0.5995 | 800 | 1.264 | 4.437 | 16.04 | 10.23 | 27.09 | 0.1369 | 8.703e-05 |
| 20m_3.3B_nvfp4 | 0.5854 | 800 | 2.166 | 2.725 | 9.369 | 5.509 | 16.85 | 0.08005 | 0.02352 |
| 50m_0.69B_bf16 | 0.6452 | 600 | 1.986 | 4.054 | 15.14 | 9.586 | 26.68 | 0.1485 | 5.835e-05 |
| 50m_0.92B_nvfp4 | 0.604 | 600 | 4.332 | 4.482 | 16.58 | 11.26 | 29.92 | 0.1787 | 0.01112 |
| 50m_2.3B_bf16 | 0.5566 | 600 | 4.874 | 8.941 | 27.39 | 18.55 | 40.03 | 0.2593 | 6.423e-05 |
| 50m_2.76B_nvfp4 | 0.5374 | 600 | 6.679 | 7.703 | 26.31 | 16.8 | 38.68 | 0.2559 | 0.01271 |
| 50m_9.2B_bf16 | 0.5093 | 600 | 6.859 | 14.01 | 37.48 | 25.51 | 47.98 | 0.3682 | 7.331e-05 |
| 50m_9.2B_nvfp4 | 0.5087 | 600 | 7.22 | 9.482 | 30.81 | 19.66 | 43.19 | 0.3027 | 0.01576 |

<!-- /all -->

The 50M high-budget NVFP4 model exceeds both high-budget smaller BF16 models, including 20M BF16 at 5.61% B34 and 12.43% overall. It also exceeds 50M BF16 at nominal 2.3B on both measures. Increasing capacity and pretraining helps. Within 20M NVFP4, increasing nominal tokens from 3.3B to 11B **improves PT loss from 0.5854 to 0.5571 and reduces final overall reward from 5.51% to 4.49%**. At the smallest nominal 10M budget NVFP4 wins outright. A universal precision penalty, a monotone function of PT loss, and an absolute 4-bit ceiling would each miss part of this evidence.

The larger NVFP4 model already starts at **7.22% B34** on the one-draw evaluation, above the smaller BF16 models’ final eight-draw pass@1 estimates. On the like-for-like one-draw evaluator, the improvement from initialization to the final three evaluations averaged **−0.54, +0.78 and +3.19 points** at 10M, 20M and 50M NVFP4. BF16 gained **+3.37, +4.69 and +6.44 points**. Larger NVFP4 learns more in this comparison and inherits a stronger starting policy. Comparing absolute endpoints conflates the two.

### Pretraining budgets and SFT comparability

The local pretraining summaries contain 17 linear-anneal NVFP4 points plus one alternate schedule. The eight W&B pretraining histories contain those 17 linear points and 27 Pavel BF16 endpoints. These are points from checkpoints at different budgets. The local pretraining extraction separately supplies 288 mainline and 62 anneal history rows. At 50M the linear NVFP4 endpoints progress from 0.6040 through 0.5546, 0.5374 and 0.5219 to **0.508703**. Changing just the 0.92B anneal from linear to 1-sqrt gives 0.603397 versus 0.603973. The nominal high-budget BF16 endpoint is 0.5093. At 5M, NVFP4 improves from 0.67894 to 0.65145 over its three saved budgets. No 5M SFT or GRPO arm is present. [Pretrain histories](../../results/pavel_repro/pretrain_history.csv) · [NVFP4 budgets](../../results/pavel_repro/nvfp4_budgets.csv) · [BF16 losses](../../results/pavel_bf16_val_loss_27.json)

The nominal token labels mask different exposures. Actual NVFP4 totals including anneal are **8.672B, 12.014B and 10.120B** at the three high-budget points. Pavel's corresponding model cards give **9.158B, 10.568B and 9.182B**. Log-linear interpolation between the last two NVFP4 50M points gives **0.51056** at 9.182B. That is a sensitivity calculation. Very close measured losses support the headline at the saved checkpoints. Their fourth decimal cannot establish equal-compute superiority. Every SFT export reports step 1572, epoch index 2, and vocabulary size 85. The BF16 lineage ties input/output embeddings. The NVFP4 lineage has separate matrices. At 20M and 50M the NVFP4 exports also carry legacy `rope_theta=10000` alongside a newer `rope_parameters` value of one million. BF16 has legacy theta one million. These differences travel with initialization in the historical comparison. [SFT archive configs](../../results/pavel_repro/sft_configs.csv) · [BF16 model cards](../../results/pavel_repro/bf16_model_cards.csv)

The RoPE field conflict has a measurable effect. The 20M and 50M NVFP4 pretraining exports declare Transformers 5.20.2 and put θ=10⁶ inside `rope_parameters`. The SFT exports declare 4.51.3 and add legacy θ=10⁴ with YaRN. In the 4.51.3 runtime, rebuilding only the rotary embedding with θ=10⁶ changes inverse-frequency entry 32 from **0.004400 to 0.0003333**. Across the same 96 held-fixed predictor positions, native-to-modified KL is **1.533 nats at 20M and 1.248 at 50M**, with **50/96 and 27/96** top choices changed. This tests a configuration switch after SFT. It neither recovers the original pretraining runtime nor measures a reward improvement. The 10M NVFP4 checkpoint retains legacy θ=10⁶ and still exhibits the RL penalty. Future lineage-matched comparisons should record the actual inverse-frequency vector at each transition. [RoPE experiment](../../results/forensics/rope_probe.json)

### Coverage and repeat success

Define coverage as the empirical probability of at least one success in eight, and repeat success as the fraction of successful draws among puzzles with any hit. Their product is exactly pass@1. The two contribution columns split the BF16-minus-NVFP4 gap symmetrically by multiplying the difference in one factor by the mean of the other. These are descriptions of the same draws. A newly covered puzzle and a previously solved puzzle cannot be identified across training from tier aggregates alone.

<!-- tier -->

| tier | puzzles | pass@1 % BF / NV | hit at least once BF / NV | success % among hit puzzles BF / NV | coverage contribution pp | repeat-success contribution pp |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 310 | 57.06 / 46.73 | 256 / 258 | 69.09 / 56.15 | -0.404 | 10.73 |
| B2 | 299 | 39.13 / 30.10 | 217 / 189 | 53.92 / 47.62 | 4.754 | 4.276 |
| B3 | 267 | 21.11 / 15.45 | 138 / 117 | 40.85 / 35.26 | 2.993 | 2.672 |
| B4 | 288 | 7.42 / 3.95 | 70 / 54 | 30.54 / 21.06 | 1.433 | 2.039 |
| B5 | 320 | 2.15 / 1.33 | 31 / 23 | 22.18 / 18.48 | 0.5082 | 0.3121 |
| B34 | 555 | 14.01 / 9.48 | 208 / 171 | 37.38 / 30.77 | 2.272 | 2.255 |
| overall | 1484 | 25.51 / 19.66 | 712 / 641 | 53.16 / 45.51 | 2.36 | 3.485 |

<!-- /tier -->

On B1, NVFP4 hits **two more puzzles** than BF16, yet BF16 produces **256 more correct answers** across the eight draws. The B1 deficit is repeatability. On B34, BF16 covers **37 more puzzles** and collects 201 more correct answers. Coverage and repeatability contribute almost exactly half the 4.53 percentage-point gap each. The B5 difference is small in absolute counts. There is no stepwise B1/B2/B5 history for these same SFT parents to establish when the difference arose.

## What the learner sees

<!-- diag -->

| run | k3 step 1 | k3 mean | ESS/N | active PPO clip % | reference k3 loss | grad norm | relative ΔW ×10⁵ | relative Δlogits % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_bf16 | 0.000101 | 0.0001413 | 0.9997 | 0 | 0.104 | 0.2444 | 4.389 | 0.5992 |
| 10m_9.2B_nvfp4 | 0.03203 | 0.0335 | 0.913 | 2.598 | 0.6411 | 0.05966 | 1.688 | 8.233 |
| 20m_11B_bf16 | 0.0001268 | 0.0001234 | 0.9998 | 0 | 0.3188 | 0.2388 | 4.09 | 0.4512 |
| 20m_11B_nvfp4 | 0.02605 | 0.02654 | 0.9289 | 2.112 | 0.2102 | 0.05058 | 1.536 | 8.403 |
| 50m_9.2B_bf16 | 6.871e-05 | 7.331e-05 | 0.9999 | 0 | 0.03653 | 0.1569 | 3.934 | 0.385 |
| 50m_9.2B_nvfp4 | 0.01757 | 0.01576 | 0.9558 | 3.305 | 0.09156 | 0.06537 | 2.507 | 6.092 |

<!-- /diag -->

Across all nine NVFP4 runs, the per-run mean rollout k3 ranges from **0.01112 to 0.03350**. Across all nine BF16 runs it ranges from **0.000058 to 0.000141**. The two ranges are disjoint. BF16 active PPO clip fractions round to zero in the console's three-decimal logging. NVFP4’s mean on the same metric ranges from 1.32% to 3.30%. The actor computes a directional clip fraction in each microbatch and averages these token means. Zero-advantage tokens and many out-of-band ratios do not activate this clipping branch. ESS uses token importance weights. It does not measure effective sample size of whole trajectories or gradients.

The logged token counts recover one sequence-scale statistic exactly. Sum k1 times policy-token count within each step, then divide by 128 trajectories per step. The mean accumulated sampled log-probability difference, log behavior minus log learner, is **16.81, 14.02 and 7.75 nats per trajectory** at 10M, 20M and 50M NVFP4. The BF16 counterparts are **0.063, 0.050 and 0.033**. Thus a seemingly high token ESS fraction can coexist with substantial accumulated discrepancy on long responses. These are means of log differences and do not determine the distribution of sequence importance weights.

At 50M, native NVFP4 uses **37.876M policy tokens** versus **34.366M** for BF16 in the same 600 updates. Total prompt-plus-response token counts are 53.029M versus 49.530M. Median measured rollout generation time at 50M was 34.86 s per update versus 30.35 s, and median total-token throughput was 2,070 versus 2,309 tokens/s. At 10M it was 3,014 versus 5,056 tokens/s. These are full-worker measurements on variable response lengths with emulated projection arithmetic. Fewer sampled tokens cannot account for the loss. Mean reference KL loss at 50M is 0.09156 versus 0.03653. Its coefficient is 0.001. Step-one reference loss rounds to zero for both arms while their behavior k3 values already differ by a factor of 256. Later reference drift and immediate behavior mismatch measure different things. An objective coefficient alone cannot determine the KL gradient's strength relative to a sparse reward gradient.

<!-- trajectories -->

| run | train reward | sampled policy NLL | response tokens | zero-adv groups | group variance bounds¹ | length cap fraction |
| --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_bf16 | 0.091 → 0.172 | 0.719 → 0.735 | 419.389 → 373.000 | 0.634 → 0.587 | 0.0577–0.0984 | 0.026 → 0.011 |
| 10m_9.2B_nvfp4 | 0.094 → 0.081 | 0.713 → 1.078 | 483.337 → 346.660 | 0.613 → 0.749 | 0.0402–0.0574 | 0.020 → 0.009 |
| 20m_11B_bf16 | 0.032 → 0.202 | 0.708 → 0.603 | 321.376 → 434.659 | 0.847 → 0.514 | 0.0558–0.0979 | 0.028 → 0.011 |
| 20m_11B_nvfp4 | 0.075 → 0.065 | 0.739 → 0.849 | 477.044 → 528.129 | 0.647 → 0.759 | 0.0385–0.0534 | 0.026 → 0.057 |
| 50m_9.2B_bf16 | 0.298 → 0.394 | 0.554 → 0.532 | 366.732 → 492.818 | 0.363 → 0.445 | 0.0806–0.1613 | 0.016 → 0.014 |
| 50m_9.2B_nvfp4 | 0.263 → 0.306 | 0.559 → 0.575 | 430.698 → 490.597 | 0.344 → 0.432 | 0.0824–0.1637 | 0.013 → 0.035 |

<!-- /trajectories -->

First and last 100-update windows are equally weighted by update. Response length includes valid environment tokens. Sampled NLL is averaged over policy tokens and estimates rollout entropy under sampling. Exact categorical entropy was disabled. The response-length cap column is the logged fraction at the cap.

![Reward, sampled policy NLL, response length, zero-advantage groups, gradient norm and reference KL in 50-update windows](../../results/forensics/learning_dynamics.png)

¹ Binary rewards and G=8 allow exact identification of the fraction of groups with zero reward advantage. I recovered all-failure and all-success counts by rounding their logged ratios times 16, and total successes by rounding mean reward times 128. Among mixed groups, each has 1–7 wins. For a group with k wins the sample variance is k(8−k)/56. Conditional on total mixed wins, allocating them as evenly as possible maximizes summed variance. Filling groups to seven as unevenly as possible minimizes it. The table gives the means of those per-update bounds. Exact group histograms were not logged.

At 50M NVFP4 actually has **more informative groups** on average, 60.79% versus 59.16%. BF16 reaches all-success groups more often, about 9.0% versus 4.0%. The variance bounds overlap. A pure lack-of-reward explanation fails at this scale. At high-budget 10M and 20M NVFP4, reward weakens, sampled entropy rises and roughly three quarters of late groups carry zero advantage. Sparse feedback plausibly **reinforces** failure there. It also results from the policy's failure to produce correct answers, so the direction of causation cannot be read from the correlation.

<!-- first -->

| run | legal parsed first move % | correct first move % | whole line correct % |
| --- | --- | --- | --- |
| 10m_9.2B_bf16 | 75.81 → 74.43 | 9.39 → 22.50 | 1.44 → 4.81 |
| 10m_9.2B_nvfp4 | 79.78 → 52.35 | 14.08 → 12.15 | 2.17 → 1.62 |
| 20m_11B_bf16 | 31.77 → 79.30 | 3.07 → 23.83 | 0.54 → 5.23 |
| 20m_11B_nvfp4 | 77.44 → 51.44 | 13.18 → 10.35 | 1.44 → 2.23 |
| 50m_9.2B_bf16 | 87.91 → 89.29 | 23.10 → 36.64 | 6.86 → 13.30 |
| 50m_9.2B_nvfp4 | 88.63 → 80.32 | 22.38 → 28.04 | 7.22 → 10.41 |

<!-- /first -->

These are online validation percentages at initialization and averaged over the final three scheduled evaluations. Missing or unparseable first moves count as failures of legality. At 50M NVFP4 the first-move accuracy improves while legality declines. At the two smaller NVFP4 sizes the legality measure declines by more than 25 points. A problem restricted to choosing among legal alternatives late in the solution cannot explain that pattern. Logging missing move, malformed move, illegal move and legal-but-wrong move separately would locate this loss of capability. [Online tier and first-move records](../../results/forensics/online.csv) · [All scalar windows](../../results/forensics/windows.csv)

### How much evidence supports an asymptote?

The W&B table reports high-budget B34 sigmoid amplitudes of **6.69% / 4.04%** at 10M and **6.70% / 3.02%** at 20M, BF16 / NVFP4. The local fixed-initial-score, weighted sigmoid analysis gives **6.42% / 2.17%** and **5.25% / 2.24%**. The local 90% profile ranges are **4.28–59.49% / 2.17–100%** at 10M and **4.52–14.15% / 1.98–8.74%** at 20M. Those ranges are conditional on the fit, approximate binomial weighting and fixed initial score. Hitting the upper admissible bound shows how little the tail is identified. The fit uses 20 and 16 post-initial evaluations respectively. The local study does not fit a 50M asymptote, and B1–B4 training histories for a benchmark-wide ceiling are unavailable. The empirical claim that survives is a **finite-budget RL performance gap**. [Local fits and profile intervals](../../results/pavel_repro/run_fits.csv) · [W&B project](https://wandb.ai/johnzhang2366-columbia-university/e2e-nvfp4)

## Frozen-checkpoint replay isolates activation quantization

I evaluated a two-by-two weight/activation precision intervention on each of the six high-budget SFT checkpoints. All other parameters, the input IDs, the masks and the logical RoPE positions were fixed within each comparison. The inputs are 16 reproducibly selected B3/B4 positions with a teacher-supplied move prefix. I compared the full-vocabulary distributions for the last six positions, once in a dense forward and once by prefilling a dynamic KV cache and feeding those same six tokens individually. Each number averages exact KL(cached ‖ full) over 96 predictor positions. These are CPU SDPA and ATen measurements with Transformers 4.51.3 and the deployed Stage 1 wrappers.

<!-- replay -->

| frozen SFT | BF W + BF A | NV W + BF A | BF W + NV A | NV W + NV A | NV/NV top-1 changes % | same-shape max Δlogp |
| --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_bf16 | 0.000131 | 0.0001093 | 0.03841 | 0.03148 | 5.208 | 0 |
| 10m_9.2B_nvfp4 | 0.000168 | 0.0001268 | 0.0753 | 0.02441 | 6.25 | 0 |
| 20m_11B_bf16 | 0.0001692 | 0.0001492 | 0.05852 | 0.062 | 7.292 | 0 |
| 20m_11B_nvfp4 | 0.0001338 | 0.0001662 | 0.0749 | 0.07921 | 10.42 | 0 |
| 50m_9.2B_bf16 | 0.000107 | 7.875e-05 | 0.04123 | 0.02552 | 7.292 | 0 |
| 50m_9.2B_nvfp4 | 0.0001043 | 0.0001195 | 0.01856 | 0.03453 | 10.42 | 0 |

<!-- /replay -->

On the 50M NVFP4-trained parent, retaining NV weights and replacing NV activations with BF16 lowers mismatch approximately **289-fold**. On the BF16-trained parent the same change lowers it from **0.02552 to 0.00007875**. The weight-only and activation-only interventions distinguish a **forward-path sensitivity** from an optimizer failure on these inputs. Substantial separation also occurs on the two smaller scales. Exact repeated full forwards agree on the checked four-row batch. Deterministic rounding can amplify changes in matrix shape and accumulation order even when no weights change.

![Cached and full replay divergence and layer trace](../../results/forensics/frozen_replay.png)

A layer trace on the 50M NVFP4 parent, holding weights in NVFP4, starts with identical inputs to the first attention projection. At the input to the MLP down projection after activation quantization, cached/full relative L2 is **0.00581, 0.13582, 0.10591** at layers 1, 6 and 12. With BF16 activations those values are **0.000474, 0.00753, 0.00547**. This identifies growth through depth and reproduces the effect without Triton, optimizer state, stochastic rounding, PPO or delayed weight publication. The first floating-point differences on the production A100 could arise in different kernels. The CPU values do not apportion the historical GPU reward deficit. [Per-layer activation trace](../../results/forensics/activation_trace.csv) · [Replay experiment](../../scripts/forensics/policy_probe.py)

## What the complete pretraining and SFT archives add

The named GCS prefix contains **49 pretraining, resume, anneal and SFT tar objects**. The inventory covers five earlier pretraining archives, eight warmup–stable–decay (WSD) final/resume archives, 18 anneal archives including the alternative schedule, and **all 18 SFT archives**. Across their 528 model-file entries there are **448 distinct file digests**. The 528 include 36 SFT optimizer-directory model copies. The SFT exports contain intermediate weights as well as the final models. In every SFT run, the final model, step 1572 and the latest-checkpoint tensors agree. Four smaller December 3 predecessor exports in the sibling spot-run prefix are separately inventoried. These counts distinguish archive members, distinct file bytes and distinct scientific endpoints. [GCS archive generations](../../results/forensics/pretrain_archives.csv) · [Archive members](../../results/forensics/pretrain_archive_members.csv) · [Tensor alias checks](../../results/forensics/pretrain_aliases.csv) · [Earlier pretraining endpoints](../../results/forensics/pretrain_legacy_endpoints.csv)

I also measured the evolution of the weight grid across **all 528** model-file entries. For each projection I kept the same 128 sampled blocks across checkpoints, computed the actual maximum over the whole matrix for its outer scale, and weighted squared norms by matrix size. Over the 288 distinct SFT exports, estimated SNR ranged from **9.852 to 10.490**. The WSD archives spanned **9.369–10.574** and the anneals **9.205–10.318**. Checked against exact pooled SNR on all 18 final SFTs, median absolute relative error was **0.207%**, maximum **1.458%**. A model-wide collapse of weight reconstruction SNR would be hard to reconcile with this history. The measurement averages over coordinates and can conceal fragile channels and directions. [All checkpoint estimates](../../results/forensics/pretrain_block_trace.csv) · [Coverage and exact calibration](../../results/forensics/pretrain_coverage.json)

**A repeated step number can identify the wrong parent.** The 20M resume tar whose latest receipt says step 6000 also contains a step-6294 file. Compared to step 6294 in the terminal WSD archive, **47.25%** of signed FP4 codes differ. For 50M, two resume archives with receipts at 4000 and 5000 both contain a file labeled 5262. Their code differences from step 5262 in the terminal archive are **87.84% and 37.12%**. The annealing startup scripts name the terminal archive. I used its step-specific tensors and verified earlier shared snapshots against their hashes. A file from an abandoned branch would turn an apparent refinement into a much larger, unrelated weight difference. [Resume lineage](../../results/forensics/pretrain_resume_lineage.csv) · [Same-step tensor differences](../../results/forensics/pretrain_resume_summary.csv)

| High-budget NVFP4 | WSD→anneal code flip % | Anneal Δ / initial error | First 100 SFT code flip % | Last 72 SFT code flip % | Last 72 decoded/master norm | Last 72 update cosine |
| --- | --- | --- | --- | --- | --- | --- |
| 5M | 37.50 | 1.084 | — | — | — | — |
| 10M | 39.96 | 1.194 | 18.82 | 0.619 | 25.67 | 0.0599 |
| 20M | 43.71 | 1.092 | 17.92 | 0.572 | 24.27 | 0.0560 |
| 50M | 49.83 | 1.670 | 19.29 | 0.658 | 18.85 | 0.0627 |

These are direct differences between tensors at the two ends of each named interval. The late SFT rows cover updates 1500–1572. Poor short-range directional fidelity already occurs late in dense SFT. Its severity depends on how far the master travels through the grid. The corresponding BF16 late-SFT update cosines were **0.643, 0.616 and 0.608**. A difference specific to GRPO is that a small change in the deployed policy changes both the sampler and the likelihood ratio used to learn from its data. [Every anneal branch](../../results/forensics/pretrain_anneal_summary.csv) · [Every SFT window](../../results/forensics/pretrain_sft_summary.csv)

The two 50M@0.92B annealing schedules provide another control. Their losses are **0.603973** and **0.603397**, yet **25.50%** of their final codes differ. From their shared starting tensor their FP32 updates have cosine **0.9195**; the 1-sqrt update has **84.14%** of the linear schedule’s norm. Very different code assignments can give almost identical pretraining loss. On both actual holdout shards I rescored 2,048 next tokens in 16 fixed windows. Parent, linear and 1-sqrt NLL were **0.61002, 0.60004 and 0.59851**. The paired 1-sqrt minus linear difference was **−0.00153** with a window-level standard error of **0.00358**, and eight windows favored each schedule. Despite the different codes, the anneals disagreed on **4.20%** of top-token predictions, with Jensen–Shannon divergence **0.00217 nats**. The flip count alone is a poor measure of either expressivity or task progress. [Holdout replay and shard hashes](../../results/forensics/pretrain_schedule_logits.json) · [Shared-parent schedule comparison](../../results/forensics/pretrain_schedule_pair.json)

## Direct checkpoint weight forensics

All 18 SFT exports store FP32 master parameters. The nine Pavel pretraining parents store BF16 tensors, and the nine NVFP4 parents store FP32 masters. I matched each SFT to its own parent, including the pinned Pavel HF revision for BF16, and analyzed every q/k/v/o and gate/up/down matrix. The 10M NVFP4 anneal stores keys with `_orig_mod.`. I removed that prefix for tensor matching only. The global parent-to-SFT projection cosine is **0.99719** for the high-budget 10M NVFP4 pair, evidence that pretraining weights survived the transition. Subtracting independently initialized BF16 and NVFP4 parameters would confound the update with the initialization.

The weight quantizer uses a tensor-wide FP32 scale max(|W|)/2688, a rounded E4M3 scale per 16 consecutive input coordinates, signed E2M1 levels of magnitude 0, 0.5, 1, 1.5, 2, 3, 4 and 6, and a final BF16 decode. For each BF16 arm I also applied the NVFP4 oracle for comparison. Every analyzed matrix's reconstructed NVFP4 weights matched the repository's eager CPU oracle elementwise. A **code flip** counts any change in signed level, including entry to or exit from zero, merging the two signed zeros. A **value change** compares decoded BF16 values, allowing scale changes with an unchanged code. The local gap is the nearest distinct code-value spacing at the initial scales, before the BF16 decode. Distance to a decision boundary can be arbitrarily smaller than that gap.

<!-- sft -->

| parent → SFT | PT SNR | SFT SNR | Δ/W | Δ/PT noise | PT RMS gap | code flip % | NV value change % | E4 scale flip % | erank(Δ)/d | stable(Δ)/d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_bf16 | 10.4 | 10.33 | 0.1343 | 1.397 | 0.01475 | 41.28 | 95.34 | 72.36 | 0.6922 | 0.02568 |
| 10m_9.2B_nvfp4 | 9.688 | 9.934 | 0.07646 | 0.7407 | 0.03624 | 36.66 | 93.71 | 46.37 | 0.6041 | 0.02014 |
| 20m_11B_bf16 | 10.46 | 10.33 | 0.127 | 1.328 | 0.01658 | 39.79 | 95.66 | 63.48 | 0.6127 | 0.02394 |
| 20m_11B_nvfp4 | 9.798 | 10 | 0.07315 | 0.7167 | 0.03979 | 37.5 | 92.29 | 47.28 | 0.541 | 0.0148 |
| 50m_9.2B_bf16 | 10.4 | 10.28 | 0.1257 | 1.308 | 0.01756 | 40 | 95.84 | 59.62 | 0.7004 | 0.02408 |
| 50m_9.2B_nvfp4 | 9.966 | 10.15 | 0.1025 | 1.021 | 0.02591 | 39.91 | 93.19 | 52.35 | 0.6332 | 0.01988 |

<!-- /sft -->

Here and in the block table, applying NVFP4 to BF16 weights is a counterfactual measurement on the BF16 master. BF16 execution uses a BF16 cast. SNR is a linear amplitude ratio, with Frobenius norms pooled by sum of squares. The high-budget SFT updates changed 36.7–39.9% of the native NVFP4 codes. The SFT stage moves across the grid over its full training window. Its late 72-update window, quantified above, has a much smaller displacement. Its LR was 3×10⁻⁴ over 1,572 steps, with a dense supervised objective. The chess RL recipe uses 10⁻⁵, a fresh AdamW state and a much sparser, changing target.

<!-- blocks -->

| SFT | E4 scale p1/50/99¹ | scale=448 % | scale=0 % | code ±6 % | zero code % | kurtosis¹ | max abs(W)/σ | erank(W)/d | stable(W)/d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_bf16 | 144 / 248 / 384 | 0.02699 | 0 | 12.64 | 6.234 | 2.629 | 8.778 | 0.8087 | 0.102 |
| 10m_9.2B_nvfp4 | 68 / 128 / 256 | 0.01058 | 0 | 11.16 | 7.244 | 3.701 | 24.77 | 0.7132 | 0.07817 |
| 20m_11B_bf16 | 144 / 272 / 384 | 0.01268 | 0 | 12.84 | 6.123 | 2.566 | 8.629 | 0.732 | 0.09554 |
| 20m_11B_nvfp4 | 52 / 128 / 256 | 0.00626 | 0 | 11.17 | 7.314 | 3.791 | 42.44 | 0.638 | 0.0603 |
| 50m_9.2B_bf16 | 160 / 288 / 384 | 0.01021 | 0 | 13.05 | 6.059 | 2.5 | 6.303 | 0.818 | 0.08696 |
| 50m_9.2B_nvfp4 | 62 / 120 / 256 | 0.004781 | 0 | 11.19 | 7.515 | 3.496 | 20.73 | 0.7938 | 0.06569 |

<!-- /blocks -->

¹ Scale percentiles are in E4 units before multiplication by the tensor-wide scale. The table gives the median matrix percentile and median ordinary kurtosis, with Gaussian reference 3. Max |W|/σ is the maximum across matrices. Zero/top code rates are pooled by element and scale occupancy by block. Top-code occupancy is expected under block-max scaling. It includes weights that round up to six without overflowing. At 20M the largest NVFP4 outlier exceeds 42 matrix standard deviations, and the typical E4 scale lies lower than for its BF16 counterpart. The native SFT SNR still stays near ten at all three scales. There is no evidence of mass scale underflow. The quantization error is large relative to an RL update even when the **weight reconstruction** SNR looks stable.

For singular values s, effective rank is exp(H(s/Σs)) and stable rank is Σs²/s₁². I divide by d=min(rows, columns) when comparing shapes. Matrix summaries use medians across matrices. Singular values were computed for every matrix using dense CPU SVD, including the tail. The experiment includes the full rank vectors, raw per-layer norms and sizes. [Per-matrix measurements](../../results/forensics/weights) · [Singular spectra](../../results/forensics/spectra)

### What the historical logs prove about the missing weights

Let rₜ = ‖Wₜ−Wₜ₋₁‖/‖Wₜ₋₁‖ be the logged step drift over all distinct model parameters. The triangle inequality gives ‖Wₜ‖ ≤ ‖W₀‖∏(1+rᵢ). Summing step lengths then gives **‖Wfinal−W₀‖ ≤ ‖W₀‖[∏(1+rₜ)−1]**. A projection-subset displacement obeys the same upper bound. Dividing by the directly measured SFT projection error bounds the requested Δ/error ratio. The reverse triangle inequality gives the analogous product of (1−rᵢ) for a lower bound on the norm at each step. The final column conservatively brackets the **mean per-update absolute all-parameter step**. It uses the widest initial-norm envelope over the whole run. On resume the worker restores the previous-weight diagnostic from the loaded checkpoint. The computation uses the JSONL measurements at their stored precision along the final lineage.

<!-- bounds -->

| historical run | SFT all-param norm | projection norm | NV error norm | max Δ/all W₀ % | max projection Δ/error | mean abs step bounds |
| --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_bf16 | 180.5 | 160.7 | 15.56 | 4.487 | 0.5207 | 0.007583–0.008278 |
| 10m_9.2B_nvfp4 | 468.6 | 390.3 | 39.29 | 1.702 | 0.203 | 0.007777–0.008044 |
| 20m_11B_bf16 | 254 | 236.9 | 22.93 | 3.326 | 0.3685 | 0.010054–0.010734 |
| 20m_11B_nvfp4 | 673.2 | 563.5 | 56.33 | 1.236 | 0.1477 | 0.010213–0.010467 |
| 50m_9.2B_bf16 | 401 | 380.3 | 37 | 2.388 | 0.2588 | 0.015405–0.016150 |
| 50m_9.2B_nvfp4 | 627.2 | 557.9 | 54.98 | 1.515 | 0.1729 | 0.015488–0.015961 |

<!-- /bounds -->

**Even perfectly aligned historical projection updates could not have traversed the initial global NVFP4 error norm.** For the three high-budget NVFP4 runs the upper bounds are **0.203, 0.148 and 0.173** times that error. Cancellation would reduce actual displacement further. This constrains an aggregate norm. It cannot determine an individual matrix's displacement, the number of boundaries crossed along the way, or the final signed codes.

Within **every NVFP4 size**, a longer pretraining budget increases the absolute SFT weight reconstruction error and reduces the available RL displacement in units of that error. The low → middle → high Δ/error upper bounds are **0.826 → 0.455 → 0.203** at 10M, **0.644 → 0.350 → 0.148** at 20M and **0.503 → 0.297 → 0.173** at 50M. Mean pre-update k3 increases in the same budget order at each size. These nine runs support a concrete alternative to a model-size ceiling. The same absolute LR is a smaller perturbation of a more heavily pretrained weight distribution, while its activation path becomes more sensitive. Lower PT loss, model age and weight scale covary here. A grid-relative LR and a fixed-weight activation intervention can separate them.

The absolute step bounds reveal a confound in interpreting relative drift. At 50M the mean all-parameter step is approximately **0.016 in both arms**, while their starting parameter norms are **627 and 401**. At 20M and 10M the pairs of absolute bounds also overlap closely. The smaller relative NVFP4 weight drift therefore provides little evidence of stalled AdamW. Meanwhile the 50M fixed-prompt relative logit drift averages **6.09% versus 0.385%**. This diagnostic uses a single opening, not sampled puzzle reward or a probability-space KL. [Historical drift bounds](../../results/forensics/drift_bounds.csv)

## What the real GRPO learners did

I recovered four 50M learners from the deployed Stage 2 workers, NVFP4 at updates **350 and 400**, and BF16 at **550 and 600**. Checkpoint retention and the different training speeds yielded different ages across arms. The two 50-update intervals have equal duration. The ring snapshots additionally provide single-update comparisons. The 50M lag-2 runs begin at the same precision-specific 9.2B SFTs as Stage 1. Each recovered `learner.pt` contains an FP32 learner, FP32 Adam moments, the scheduler, RNG states and three consecutive parameter snapshots. I verified ZIP CRCs locally and recorded SHA-256 digests. The analysis verifies model precision, rollout precision, lag, stored version, parameter shapes, and bitwise equality between the latest snapshot and the learner. Times are expressed in completed learner updates. Zero in the table is the exact SFT. Successive rows on a given arm may reuse an endpoint and describe one training seed. A code-change rate compares two states. Codes can cross boundaries and return between them, so a cumulative endpoint rate undercounts coordinates that ever changed. [Checkpoint measurements and inventories](../../results/forensics/stage2_learners)

<!-- saved_weights -->

| precision | updates | ‖Δmaster‖ | ‖Δnative‖ | Δmaster / initial NV error | FP4 codes changed % | native values changed % | native/master norm | cosine | erank master / d | erank native / d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | 0→550 | 1.63 | 1.847 | 0.04406 | 2.013 | 65.78 | 1.133 | 0.8825 | 0.6629 | 0.8089 |
| BF16 | 549→550 | 0.0162 | 0.1503 | 0.0004379 | 0.02107 | 3.045 | 9.274 | 0.1076 | 0.645 | 0.8754 |
| BF16 | 0→600 | 1.704 | 1.913 | 0.04604 | 2.104 | 66.83 | 1.123 | 0.8904 | 0.6625 | 0.8037 |
| BF16 | 599→600 | 0.0162 | 0.1505 | 0.0004377 | 0.0209 | 3.044 | 9.293 | 0.1077 | 0.6453 | 0.8755 |
| BF16 | 550→600 | 0.4301 | 0.7865 | 0.01162 | 0.5376 | 34.12 | 1.829 | 0.5467 | 0.652 | 0.9025 |
| NVFP4 | 0→350 | 1.475 | 16.38 | 0.02682 | 1.653 | 7.9 | 11.11 | 0.1008 | 0.6423 | 0.8891 |
| NVFP4 | 349→350 | 0.01588 | 1.722 | 0.0002888 | 0.01831 | 0.03301 | 108.5 | 0.01055 | 0.6485 | 0.1117 |
| NVFP4 | 0→400 | 1.586 | 16.96 | 0.02885 | 1.764 | 9 | 10.69 | 0.1046 | 0.6377 | 0.892 |
| NVFP4 | 399→400 | 0.01469 | 1.685 | 0.0002673 | 0.01755 | 0.03262 | 114.7 | 0.01018 | 0.648 | 0.1102 |
| NVFP4 | 350→400 | 0.4295 | 8.894 | 0.007813 | 0.4929 | 2.541 | 20.71 | 0.05482 | 0.6489 | 0.8173 |

<!-- /saved_weights -->

For the requested **NV350 versus BF600** comparison, their cumulative master displacements were **1.475 and 1.704**, with native displacements **16.379 and 1.913**. On their last updates the master norms were **0.01588 and 0.01620**, the native/master norm ratios **108.50 and 9.29**, and the update cosines **0.01055 and 0.10772**. Each pair of numbers lists NVFP4 first. The additional NV400 and BF550 saves supply the equal-duration comparison below.

All rows pool the seven projection families over **47,185,920** coordinates. BF16's native values are BF16 casts. Its FP4 code and reconstruction-error columns describe applying the NVFP4 quantizer to the same BF16 learner masters. Eranks are median per-matrix effective ranks divided by the smaller matrix dimension. A one-step difference, a 50-step difference and a cumulative difference measure separate phenomena. Compare equal-width intervals across arms with the training ages printed in the table. The recovered production learners are 50M models. The smaller-model comparisons elsewhere in this report come from archived training curves, SFT weights, historical drift bounds and explicitly labeled pilots.

![Singular spectra of production master and forward-weight changes for one update and cumulative adaptation](../../results/forensics/real_learner_spectra.png)

Across the 50-update windows, **0.493%** of NVFP4 signed codes and **2.541%** of NVFP4 decoded values changed, versus **34.123%** of native BF16 values. The normalized effective ranks of the master changes were **0.649 and 0.652**, while their forward-weight counterparts were **0.817 and 0.903**. The NVFP4 change projected onto the master direction with length **1.135×** the master displacement, alongside a **20.676×** orthogonal component. A small cosine here coexists with progression in the intended direction. Over the full SFT→400 interval, only **27 of 47,185,920** master coordinates moved by at least a whole local code spacing, yet **1.764%** ended in a different signed code. Weights start at different distances from boundaries, and scales also move.

![Update geometry across one step, fifty updates and the entire GRPO trajectory](../../results/forensics/stage2_learners/geometry_nv400_bf600.png)

**The low-rank claim reverses with the measurement window.** At NVFP4 step 350 the final decoded update’s median lower-half spectral energy was zero; the corresponding median was **16.0%** for the cumulative SFT→350 difference. At that horizon, the normalized effective ranks of master and native differences were **0.642 and 0.889**. Individual sparse jumps can fill many directions over hundreds of updates. A single update is informative about the local optimizer geometry but would give the wrong answer about the span of the learned adaptation. The plot uses layer 6’s MLP down projection with each spectrum divided by its own leading singular value. The plot stops at a relative singular value of 10⁻⁸. The table and the downloadable spectra cover all layers, including values below that display limit.

The following stable ranks and tail energies are medians over the 84 projection matrices. Stable rank gives more weight to the leading singular values than entropy-based effective rank. The single-step tail can be numerically zero in a sparse forward-weight difference.

<!-- saved_spectral -->

| precision | updates | stable rank master / d | stable rank native / d | lower-half energy, master | lower-half energy, native |
| --- | --- | --- | --- | --- | --- |
| BF16 | 0→550 | 0.02694 | 0.03464 | 0.03282 | 0.09645 |
| BF16 | 549→550 | 0.027 | 0.1934 | 0.02928 | 0.1485 |
| BF16 | 0→600 | 0.02749 | 0.03408 | 0.03286 | 0.09313 |
| BF16 | 599→600 | 0.02619 | 0.1946 | 0.02796 | 0.1478 |
| BF16 | 550→600 | 0.02902 | 0.08788 | 0.03192 | 0.1798 |
| NVFP4 | 0→350 | 0.01308 | 0.2004 | 0.02861 | 0.16 |
| NVFP4 | 349→350 | 0.02157 | 0.01717 | 0.02812 | 0 |
| NVFP4 | 0→400 | 0.01314 | 0.2024 | 0.02753 | 0.1624 |
| NVFP4 | 399→400 | 0.02218 | 0.01748 | 0.02813 | 1.812e-31 |
| NVFP4 | 350→400 | 0.02005 | 0.1193 | 0.02823 | 0.1034 |

<!-- /saved_spectral -->

<!-- saved_families -->

| projection | BF Δ/W % | NV Δ/W % | NV signed code flip % | BF cosine | NV cosine | BF native erank/d | NV native erank/d | BF native tail energy | NV native tail energy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_proj | 0.4175 | 0.3132 | 1.493 | 0.8778 | 0.1037 | 0.809 | 0.8918 | 0.09447 | 0.1624 |
| k_proj | 0.4539 | 0.3281 | 1.614 | 0.8927 | 0.1076 | 0.6917 | 0.7451 | 0.04658 | 0.06691 |
| v_proj | 0.4484 | 0.3113 | 1.808 | 0.8904 | 0.1054 | 0.6614 | 0.7396 | 0.03903 | 0.06502 |
| o_proj | 0.4075 | 0.3091 | 1.525 | 0.8729 | 0.1049 | 0.8097 | 0.8905 | 0.09765 | 0.1613 |
| gate_proj | 0.4597 | 0.2477 | 1.927 | 0.8947 | 0.0998 | 0.8593 | 0.9292 | 0.1312 | 0.2131 |
| up_proj | 0.4662 | 0.2347 | 2.019 | 0.8972 | 0.1012 | 0.8522 | 0.9288 | 0.126 | 0.2126 |
| down_proj | 0.4746 | 0.3577 | 1.723 | 0.9001 | 0.1125 | 0.8686 | 0.9345 | 0.1428 | 0.2225 |

<!-- /saved_families -->

The family and block tables use the latest recovered version per arm, with versions given below. At NV350 the RMS last master step was 2.31×10⁻⁶ per coordinate against an RMS local code spacing of 0.02615. A weight reconstruction SNR around ten conceals that roughly 11,300-fold scale difference. Tail energy is the fraction of squared singular values in the lower half, summarized by the median over layers.

<!-- saved_blocks -->

| precision | step | SFT ‖W‖ | RL ‖W‖ | SFT NV error | RL NV error | SFT SNR | RL SNR | E4 scale change % | zero scale % | top code % | RL erank(W)/d | RL stable(W)/d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | 600 | 380.3 | 380.3 | 37 | 37 | 10.28 | 10.28 | 2.636 | 0 | 13.05 | 0.818 | 0.08691 |
| NVFP4 | 400 | 557.9 | 557.9 | 54.98 | 54.97 | 10.15 | 10.15 | 2.013 | 0 | 11.19 | 0.7938 | 0.0657 |

<!-- /saved_blocks -->

At NV400 the matrix-median E4M3 p1/p50/p99 remained **62/120/256**, versus **160/288/384** for BF600 measured on the same hypothetical NVFP4 grid. NV400 median kurtosis was **3.496**, with maximum coordinate magnitude **20.72** matrix standard deviations. At the SFT those values were **3.496** and **20.73**. At the endpoint, **0.004815%** of NV400 scales reached 448 and **0%** underflowed to zero. These global summaries show little redistribution during RL, even as individual blocks change scales. [All transition and scale statistics](../../results/forensics/stage2_learners/50m_nvfp4_lag2/global_step_400/transitions.csv)

### Adam, scale movement and reversals

<!-- saved_steps -->

| precision | step | consecutive master cosine | consecutive native cosine | native changes, first / second | returned to initial / changed twice | Adam normalized first moment RMS | √v̂ ≤ ε % | unchanged masters % | Adam replay exact % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | 550 | 0.8853 | -0.03021 | 1,424,549 / 1,436,762 | 43,786 / 365,218 | 0.2359 | 0 | 0.0597 | 99.98 |
| BF16 | 600 | 0.8566 | -0.03922 | 1,395,339 / 1,436,441 | 55,025 / 365,901 | 0.2358 | 0 | 0.06113 | 99.98 |
| NVFP4 | 350 | 0.8901 | -0.03247 | 16,728 / 15,577 | 446 / 448 | 0.2311 | 1.267 | 0.07823 | 99.98 |
| NVFP4 | 400 | 0.9219 | -0.01828 | 51,267 / 15,392 | 342 / 377 | 0.2139 | 1.269 | 0.08504 | 99.98 |

<!-- /saved_steps -->

At NV350 the two actual FP32 moves had cosine **+0.890**. Their decoded counterparts had cosine **−0.0325**. Of the 261 individual signed codes that flipped in both steps, **all 261 returned to their starting code**. Among decoded values the return count was **446/448**. In **54** of those 261 code returns the underlying master coordinate kept moving in the same direction; a moving block or outer scale can reverse a code without reversing the master. On the BF600 learner native BF16 changes also had a slightly negative consecutive-step cosine. The informative difference is the frequency and magnitude of the changes: at BF600 **3.044%** of forward values changed in the last step, compared with **0.03301%** at NV350. Holding NV350 scales fixed still gave **92.7×** norm amplification for the last step and **9.45×** cumulatively. Scale changes contribute; within-block code boundaries alone produce large effects. [Snapshot and scale analyses](../../scripts/forensics/saved_learner_dynamics.py)

At NV400 all **179** signed codes that flipped in both of its last two steps again returned to their initial levels. In **47** of those reversals the corresponding masters continued monotonically. Fixing scales retained **103.57×** amplification, compared with **114.66×** on the live scale grid. The single-step discrepancy recurs after another 50 optimizer updates.

The NV350 endpoint displacement retained **26.40–26.64%** of the recorded FP32 path length. The historical Stage 1 bound allowed the extreme of perfectly aligned updates. Real production data put a number on the cancellation in this run. Reconstructing the last NV350 Adam step from the saved parameter groups and bias-corrected moments matched **99.98%** of projection coordinates bit-for-bit. Its relative error was below 10⁻⁵. Approximately **1.27%** of projection coordinates had √v̂ ≤ Adam ε at NV350, versus essentially zero at BF600. The RMS normalized first moment was about **0.23 in both**. This leaves room for specific weak-gradient channels while ruling out widespread failure of Adam to write the FP32 masters in these measured steps.

**Did the grid erase the descent component?** I multiplied each last-step displacement by the saved, bias-corrected Adam first moment and summed over all projection coordinates. The native dot was negative in **84/84 matrices at each of the four saved updates**. Native/master signed-dot ratios were **0.9953 and 0.9982** for BF550 and BF600, and **1.1945 and 1.2275** for NV350 and NV400. The latter two native cosines with the positive first moment were only **−0.00838 and −0.00814**, owing to the much larger total displacement. At those two NV steps, coordinates that changed signed FP4 code contributed **94.90% and 93.32%** of the net EMA dot. The gradient EMA is a historical surrogate. Its directional component is preserved at the measured steps, while the objective value, curvature, actual current-batch gradient and reward remain separate quantities. This points toward excess movement in other directions as a sharper hypothesis than simple loss of the intended update. [Signed-dot measurements](../../results/forensics/stage2_learners/adam_moment_alignment.csv) · [Every projection](../../results/forensics/stage2_learners/adam_moment_alignment_layers.csv)

**The weak Adam coordinates are concentrated in identifiable MLP channels.** At NV350, 353 of 1,536 layer-0 SwiGLU channels had at least half of gate, up and down projection coordinates jointly dominated by ε, and 280 met a 90% cutoff in all three projections. Every other layer had zero channels meeting the joint 50% criterion. On 1,306 real prefix tokens these 353 channels already carried just **1.095×10⁻⁷** of layer-0 SwiGLU-product energy before activation quantization in the SFT. After native activation quantization **99.22%** of their values were exactly zero at SFT and **99.17%** at RL350; 93 and 78 entire channels, respectively, were zero across this finite probe. With identical NV350 weights and BF16 activations the selected group had zero exact zeroes but still carried only about **1.09×10⁻⁷** of the energy. This is a pre-existing concentration of signal which the activation grid intensifies. Energy and optimizer statistics on sampled tokens cannot establish the channels’ importance to chess reward. [Channel identification](../../results/forensics/stage2_learners/50m_nvfp4_lag2/global_step_350/mlp_channel_summary.json) · [Activation measurements](../../results/forensics/stage2_learners/50m_nvfp4_lag2/global_step_350/layer0_group_activity.csv)

I then zeroed exactly those 353 intermediate channels at the input to the layer-0 down projection, after quantization. The replay at NV350 changed **5/96** top-token predictions, with KL **0.03067**. Two size-matched random channel sets changed **33/96 and 35/96**, with KL **0.6452 and 0.7363**. A no-lesion control reproduced the outputs exactly. Their small mean activation energy coexists with a measurable effect downstream. Changing Adam ε from 10⁻⁸ to 10⁻⁹ in the saved moments would increase the selected channels’ adaptive update norm **2.350×** and the whole MLP update norm **1.016×**. The selection also persists across training. Of 353 channels at NV350 and 355 at NV400, **352** overlap. The NV400 ε intervention gives **2.396×** for that group and **1.015×** for all MLPs. With the NV350 weights held fixed, switching to BF16 activations reduced the selected lesion’s KL to **0.0002691** and its top-token changes to **2/96**. The two random-lesion KLs remained large at **0.704 and 0.661**. With native activations, the lesion’s relative L2 perturbation across 1,306 valid token vectors grew from **0.000134** after the first layer to **0.1200** after final normalization. With BF16 activations it went from **0.000369** to **0.00765**. The smaller initial native perturbation grew to the larger final effect. These are frozen-checkpoint interventions. It supplies a targeted intervention and a reason to give wholesale optimizer retuning lower priority than the activation experiment. [Channel lesions](../../results/forensics/stage2_learners/50m_nvfp4_lag2/global_step_350/layer0_lesion.csv) · [Stage 2 module and bitwise baseline check](../../results/forensics/stage2_learners/50m_nvfp4_lag2/global_step_350/layer0_lesion_provenance.json) · [Perturbation by layer](../../results/forensics/stage2_learners/50m_nvfp4_lag2/global_step_350/layer0_lesion_depth.png) · [Adam ε control](../../results/forensics/stage2_learners/50m_nvfp4_lag2/global_step_350/adam_epsilon_control.csv)

### The same real Adam step on two different grids

I decoded the same before/after masters through both forward grids at each checkpoint. Two controls reflect the FP32 displacement about the starting weights or cyclically shift it by 1, 7 or 11 positions inside each 16-weight block. These shifts preserve each block's update magnitudes and sign counts and break their assignment to individual coordinates. All scales are recomputed for each candidate. Shifted columns average the three controls. No model was trained on the alternative grid in this test.

<!-- saved_grid -->

| learner | step | forward grid | actual changes % | amplification | cosine | aligned multiple | reverse changes % | shifted changes % | shifted cosine |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 600 | bf16 | 3.044 | 9.293 | 0.1077 | 1.001 | 3.044 | 3.045 | 0.1078 |
| bf16 | 600 | nvfp4 | 0.1138 | 91.63 | 0.01083 | 0.9928 | 0.06154 | 0.1036 | 0.01091 |
| nvfp4 | 350 | bf16 | 2.903 | 10.57 | 0.0946 | 0.9998 | 2.902 | 2.929 | 0.09498 |
| nvfp4 | 350 | nvfp4 | 0.03301 | 108.5 | 0.01055 | 1.145 | 0.03555 | 0.03399 | 0.01059 |
| nvfp4 | 400 | bf16 | 2.71 | 10.97 | 0.09116 | 1 | 2.709 | 2.735 | 0.09139 |
| nvfp4 | 400 | nvfp4 | 0.03262 | 114.7 | 0.01018 | 1.167 | 0.1069 | 0.0574 | 0.01002 |

<!-- /saved_grid -->

On the BF600 trajectory, changing only the measurement grid from BF16 to NVFP4 takes amplification from **9.29× to 91.63×**, and cosine from **0.1077 to 0.01083**. Applying BF16 to the NV350 step moves the quantities the other way, from **108.50× to 10.57×** and **0.01055 to 0.09460**. This substantially narrows the explanation for the small local cosine. It occurs even for the BF16-trained trajectory when that exact step is decoded through the FP4 grid. Under native NV350, only **0.1947%** of weights at the start of the last update were within 0.001 local code spacings of a decision boundary; the SFT value was **0.2052%**. The three within-block shifts gave similar angular alignment to the true update. This test found little evidence of wholesale attraction to thresholds, or of learned avoidance sufficiently strong to explain the one-step effect. [Boundary fractions and counterfactual grid measurements](../../results/forensics/stage2_grid)

### The saved learners in probability space

I replayed 16 fixed B3–B4 chess contexts with teacher-supplied move prefixes, using both the archived Stage 2 full scorer and its autoregressive KV-cache path on CPU SDPA. Each KL here integrates over the full vocabulary at the last six positions, giving **96** predictor positions. T denotes the saved learner version. Age-two full→full compares masters T−2 and T with identical scoring layout. Age-two cache→full includes both a version change and a layout change. The target column is the mean log-probability change on the 16 correct destination-square tokens at the last position. It is a conditional chess diagnostic. Historical correctness of complete sampled lines is measured separately.

<!-- saved_policy -->

| precision | step | activations | KL SFT→T | Δ target logp | KL cache→full at T | KL age 2, full→full | KL age 2, cache→full | KL last step, full→full | consecutive logit-step cosine |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | 600 | bf16 | 0.2903 | -0.1035 | 0.0002406 | 0.0003222 | 0.0002959 | 0.0004622 | -0.4999 |
| NVFP4 | 350 | bf16 | 0.2403 | 0.2979 | 8.56e-05 | 0.0003539 | 0.0003072 | 0.0004903 | -0.4554 |
| NVFP4 | 350 | nvfp4 | 0.2671 | 0.02495 | 0.02115 | 0.11 | 0.113 | 0.03891 | -0.4448 |
| NVFP4 | 400 | bf16 | 0.2433 | 0.2731 | 6.817e-05 | 0.0002473 | 0.0002865 | 0.0001993 | -0.4286 |
| NVFP4 | 400 | nvfp4 | 0.2722 | 0.04463 | 0.02742 | 0.03887 | 0.05503 | 0.05399 | -0.4808 |

<!-- /saved_policy -->

Holding the actual masters fixed separates two effects. At NV350 the KV/full layout difference drops **247-fold** with BF16 activations. Even with identical full scoring layouts, the same 348→350 pair drops **311-fold**, and the last single step drops **79-fold**. Each of the 16 puzzle-level age-two KLs was larger with native activations. Omitting one puzzle at a time gave a **148–352×** ratio of mean KLs. Across the full SFT→350 interval, the native and BF16-activation probability displacements had cosine **0.879** and norm ratio **1.016**. On the last single step the corresponding values were **−0.181** and **10.77**. At 398→400 the native/full-path KL was **0.03887** versus **0.0002473** with BF16 activations, a **157×** ratio. Dropping any one puzzle gave **146–180×**. The last-step KL ratio was **271×**; the same-master KV/full ratio was **402×**. The SFT→400 probability displacement again had similar direction and norm across activation settings, with cosine **0.870** and ratio **1.014**. These are two windows of one training run evaluated on the same contexts. These interventions show a strong dependence of short-range policy drift on activation precision, superimposed on a more coherent long-range change. They do not estimate the reward of training a learner with BF16 activations. [Direction and sensitivity by interval](../../results/forensics/stage2_policy/activation_concordance.csv) · [Per-puzzle KLs](../../results/forensics/stage2_policy/activation_puzzle_kl.csv)

I completed the full two-by-two precision intervention on the same two pairs of saved NVFP4-trained masters. Each cell gives the forward KL with the **same** weight and activation format applied at both ends. All four conditions use identical teacher-forced contexts and scorer layout.

| Projection weight precision | Activation precision | KL, 348→350 | KL, 398→400 |
| --- | --- | --- | --- |
| BF16 | BF16 | 0.0001282 | 0.0003238 |
| BF16 | NVFP4 | 0.05631 | 0.12159 |
| NVFP4 | BF16 | 0.0003539 | 0.0002473 |
| NVFP4 | NVFP4 | 0.11005 | 0.03887 |

The large short-range sensitivity follows activation precision on **both** weight grids. Under NVFP4 activations, switching weights to BF16 roughly halves the first KL and more than triples the second. Across these controlled windows, changing weight precision alone has no consistent direction of effect on local policy KL. A switch applied after training also changes the starting policy, so each cell measures sensitivity around its own counterfactual policy. [Step 350 factorial replay](../../results/forensics/stage2_policy/factorial_350/full_to_full.csv) · [Step 400 factorial replay](../../results/forensics/stage2_policy/factorial_400/full_to_full.csv)

The 50-update intervals whose master norms matched within 0.14% produced full-policy KL **0.05441 on NV350→400** and **0.01107 on BF550→600**. Switching only the NV activations to BF16 gave **0.00774**. At this intermediate horizon, native and mixed NV probability changes had cosine **0.397** and norm ratio **3.056**. The same native learner’s 348→350 two-step KL, **0.11005**, exceeded its 350→400 fifty-step KL, **0.05441**. Endpoint KL depends on the particular states and directions and need not grow with interval length. [Fifty-update probability comparisons](../../results/forensics/stage2_policy/fifty_update_windows.csv) · [Activation concordance](../../results/forensics/stage2_policy/fifty_update_activation_concordance.json)

![Activation precision and policy KL for identical production weights, tokens and scoring paths](../../results/forensics/stage2_policy/activation_precision_kl.png)

The adjacent logit-step cosine uses vocabulary-mean-centered logits at these fixed positions. Exact full-vocabulary KLs in this table need not agree numerically with production sampled-token k3 on different trajectories, hardware and sequence lengths. [Frozen production-learner scores](../../results/forensics/stage2_policy)

### A new GRPO update with the actual chess reward

Starting from each high-budget SFT, I sampled eight answers per prompt from the full categorical distribution at T=1, using the first four single-move puzzles in the actual 62,288-row training parquet. I used its full tokenized prompts, native precision, the archived reward parser, the terminal `<call_env>`, binary outcomes, group sample-SD normalization, behavior-token log probabilities, token-masked clipped PPO and one FP32 AdamW step. I preserved 16-trajectory token-mean loss groups, using eight-row forward chunks. The reference at initialization has zero KL derivative for an identical scorer. I saved the new parameter tensors and the rollout IDs, masks, old log probabilities and rewards. The pilots run locally on CPU, have four prompt groups, cap responses at **256** tokens, and cover only one-move targets. Production used 16 prompts including multi-move puzzles and up to 1,024 response tokens. Each pilot is a measured fresh update, independent of the missing historical final.

<!-- pilot -->

| fresh update | wins per group /8 | master Δ norm | Δ/NV error | NV code flip % | native value change % | native Δ / master Δ | cos(native, master) | erank master/d | erank native/d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_bf16 | 1/0/0/2 | 0.03432 | 0.002206 | 0.1259 | 13.89 | 4.596 | 0.2176 | 0.7354 | 0.8593 |
| 10m_9.2B_nvfp4 | 1/0/0/0 | 0.03418 | 0.0008698 | 0.1042 | 0.366 | 84.03 | 0.02012 | 0.7306 | 0.2907 |
| 20m_11B_bf16 | 2/0/0/1 | 0.04516 | 0.00197 | 0.1096 | 12.56 | 4.866 | 0.2054 | 0.6814 | 0.7882 |
| 20m_11B_nvfp4 | 0/0/0/0 | 6.559e-05 | 1.164e-06 | 2.445e-05 | 8.803e-05 | 1968 | -0.0003657 | 0.6615 | 0 |
| 50m_9.2B_bf16 | 6/5/1/4 | 0.06848 | 0.001851 | 0.1037 | 11.93 | 5.003 | 0.1996 | 0.8056 | 0.9152 |
| 50m_9.2B_nvfp4 | 2/0/1/3 | 0.06776 | 0.001233 | 0.1029 | 0.4783 | 59.3 | 0.02051 | 0.7994 | 0.4253 |

<!-- /pilot -->

On the 50M NVFP4 pilot, six of 32 answers succeeded, 19 reached the response cap, and 6,952 policy tokens contributed to the diagnostic. Pre-update k3 was **0.02248** and active clipping **5.47%**. Its FP32 projection displacement was **0.06776**, only **0.00123×** initial weight quantization error. The native displacement was approximately **4.02**, delivered by changing a small minority of coordinates. On the same four prompts BF16 solved **16/32**, reached the cap on four draws, and had pre-update k3 **0.00006786** with zero active clipping. Across 10M, 20M and 50M the fresh chess k3 values were 0.03552, 0.02661 and 0.02248 for NVFP4, versus 0.000109, 0.000116 and 0.0000679 for BF16. The 20M BF16 pilot had pre-clip gradient norm 1.059 and triggered norm clipping. A four-prompt, capped evaluation is too small for a population win-rate comparison.

I also recomputed the *gradient itself* twice on the saved 50M NVFP4 trajectories, keeping tokens, rewards, masks, master weights, microbatches and backward rule identical. The production behavior denominator versus a detached same-forward denominator gave **cosine 0.688** over all parameters and **0.591 over projections**. The production gradient had **70.2%** of the diagnostic gradient's norm overall and **62.4%** on projections. Repeating the identical intervention on the BF16 pilot gave cosines **0.99930 and 0.99925**. The all-parameter relative gradient difference was **72.60% for NVFP4 and 3.78% for BF16**, normalized by each arm’s same-forward gradient norm. Thus 5.47% active clipping and importance reweighting can materially rotate a real chess update. The ratio-one version is a diagnostic, since it removes the correction for the policy that generated these data. This single-batch comparison does not determine which gradient has better expected return. [Gradient experiment](../../scripts/forensics/ratio_gradient.py)

The 20M NVFP4 pilot supplies a negative control. All 32 outcomes were zero, the reward gradient norm was exactly zero, and all 28 capped trajectories ended without a win. AdamW decay alone produced a master projection displacement of 0.00006559. Just **five of 20,447,232** projection weights changed signed code. Across **20,542,464** model parameters, the stored pilot exactly equals the SFT multiplied in FP32 by the AdamW decay factor (1−10⁻⁷). Just **18 decoded values** changed, all in the MLP. With only those projection matrices updated on the frozen SFT, held-out KL was **0.03244**. The full decay-only update produced **0.04303 nats** and changed the top token at **10/96** predictor positions. Multiplying a fresh model’s parameters directly by the same FP32 factor independently reproduced both numbers. Holding the same NVFP4 weights and changing only activation precision to BF16 reduced that decay-induced KL to **0.0001893**, a **227-fold** reduction, and top-choice changes to **1/96**. [BF16-activation control](../../results/forensics/decay_control_bf16_activation.json) Even a step with zero reward gradient can change the policy on these inputs. Production steps can contain a mixture of informative and zero-advantage groups, a reference gradient and Adam momentum. The aggregate contribution of decay over those steps remains unknown. The large amplification ratio in that row divides by the tiny decay step. [Decay-only control](../../results/forensics/decay_control.json) In the one-decision experiment below this same checkpoint received a nonzero gradient, making its learning update measurable.

Decomposing the decoded step into a component along the FP32 step and a perpendicular component gives a more informative interpretation of the low cosine. In units of the FP32 step norm, the 50M NVFP4 components are **1.216 and 59.288**. The BF16 components are **0.999 and 4.902**. Only **0.042%** of NVFP4 decoded-update energy lies on the intended direction, but its aligned amplitude is comparable to the intended step. This is consistent with rare threshold crossings supplying a useful average response and a large perpendicular perturbation. Whether these perturbations cancel or accumulate over many steps remains open. The relevant downstream metric is their effect on the policy.

I applied the measured chess update in three ways to the original SFT. I changed only the seven projection families, only the other parameters (embeddings, head and normalization), or all parameters together. All conditions for a given checkpoint used identical held-out benchmark contexts at native precision. The 10M and 20M runs cover 16 contexts and 96 predictor positions. I used two B3 and two B4 contexts (24 positions) for this additional 50M test after the larger CPU replay was repeatedly interrupted. The separate frozen cached/full test used all 96 positions at every size. The KL direction is original to modified. The cosines compare logit changes after subtracting the vocabulary mean at each position. The interaction is the norm of the full logit change minus the sum of the two subset changes, divided by the full-change norm. Large interaction makes independent attribution to a parameter subset unreliable. [Parameter-subset experiment](../../scripts/forensics/update_logits.py)

<!-- subsets -->

| chess pilot | KL projections only | KL other only | KL full | cos(projections, full) | cos(other, full) | interaction / full norm | new top choices / positions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_bf16 | 0.0008895 | 0.0002901 | 0.001059 | 0.8083 | 0.3888 | 0.8349 | 1/96 |
| 10m_9.2B_nvfp4 | 0.1781 | 0.1563 | 0.1918 | 0.531 | 0.4814 | 1.389 | 29/96 |
| 20m_11B_bf16 | 0.002074 | 0.0003862 | 0.001872 | 0.8251 | 0.2265 | 0.8103 | 4/96 |
| 20m_11B_nvfp4 | 0.03244 | 0.02292 | 0.04303 | 0.7591 | 0.4459 | 0.7164 | 10/96 |
| 50m_9.2B_bf16 | 0.0006774 | 0.0002132 | 0.001142 | 0.7418 | 0.3188 | 0.8192 | 0/24 |
| 50m_9.2B_nvfp4 | 0.03242 | 0.05407 | 0.04738 | 0.4973 | 0.4564 | 1.342 | 4/24 |

<!-- /subsets -->

At 50M NVFP4 the projection-only, other-parameters-only and full changes gave KLs of **0.0324, 0.0541 and 0.0474**. The logit interaction norm was **1.34×** the complete logit-change norm. On the same 24 positions the 50M BF16 pilot produced full KL **0.00114** with no top-choice changes. Even with the original projection weights, a small change to embeddings, normalization and head weights can substantially change the policy. This is a reason to test activation precision alongside the weight grid. Fractions of parameter-space update energy do not directly apportion policy drift.

The same updates can also be compared directly with a local grid gap. Quantization SNR is almost blind to the direction of the update. A large change in the **difference** can coexist with nearly unchanged SNR for the weight matrix itself.

<!-- gaps -->

| pilot | RMS SFT gap | RMS master step | RMS step/gap | abs step ≥ gap % | E4 scale flip % | NV Δ energy on unchanged codes % | NV SNR before → after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_bf16 | 0.01488 | 9.992e-06 | 0.0006714 | 0 | 0.1518 | 9.89 | 10.327786 → 10.327678 |
| 10m_9.2B_nvfp4 | 0.03666 | 9.95e-06 | 0.0002714 | 0 | 0.1034 | 6.859 | 9.934402 → 9.937364 |
| 20m_11B_bf16 | 0.01669 | 9.987e-06 | 0.0005985 | 0 | 0.1206 | 10.36 | 10.331538 → 10.328021 |
| 20m_11B_nvfp4 | 0.04015 | 1.451e-08 | 3.613e-07 | 0 | 7.825e-05 | 2.388 | 10.002439 → 10.002438 |
| 50m_9.2B_bf16 | 0.01765 | 9.968e-06 | 0.0005647 | 0 | 0.1147 | 9.98 | 10.277610 → 10.277490 |
| 50m_9.2B_nvfp4 | 0.02614 | 9.865e-06 | 0.0003773 | 0 | 0.1148 | 7.678 | 10.147386 → 10.147196 |

<!-- /gaps -->

<!-- layers -->

| 50M pilot | projection | master Δ/W ×10⁴ | NV flip % | amplification | cosine | stable Δ/d | stable native Δ/d | master tail energy | native tail energy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | down_proj | 1.916 | 0.1058 | 4.85 | 0.2062 | 0.05324 | 0.3518 | 0.1414 | 0.2463 |
| bf16 | gate_proj | 1.854 | 0.1037 | 4.939 | 0.202 | 0.04317 | 0.3466 | 0.1349 | 0.2455 |
| bf16 | k_proj | 1.826 | 0.1045 | 4.983 | 0.201 | 0.0328 | 0.1969 | 0.05095 | 0.09055 |
| bf16 | o_proj | 1.623 | 0.1011 | 5.266 | 0.1895 | 0.02374 | 0.275 | 0.09487 | 0.192 |
| bf16 | q_proj | 1.681 | 0.09743 | 5.194 | 0.1918 | 0.03768 | 0.2859 | 0.0978 | 0.1925 |
| bf16 | up_proj | 1.878 | 0.1066 | 4.889 | 0.2039 | 0.04611 | 0.3581 | 0.1329 | 0.2452 |
| bf16 | v_proj | 1.771 | 0.1052 | 5.071 | 0.198 | 0.01827 | 0.1975 | 0.04682 | 0.09274 |
| nvfp4 | down_proj | 1.508 | 0.1019 | 56.37 | 0.02226 | 0.04803 | 0.09442 | 0.1412 | 0.03918 |
| nvfp4 | gate_proj | 1.097 | 0.1156 | 60.96 | 0.02007 | 0.02912 | 0.07099 | 0.1292 | 0.03408 |
| nvfp4 | k_proj | 1.47 | 0.09591 | 57 | 0.02109 | 0.03083 | 0.02957 | 0.04912 | 2.355e-15 |
| nvfp4 | o_proj | 1.274 | 0.08419 | 60.9 | 0.01996 | 0.0179 | 0.05182 | 0.09454 | 1.593e-14 |
| nvfp4 | q_proj | 1.426 | 0.08807 | 56.64 | 0.02051 | 0.0245 | 0.04979 | 0.09336 | 0.0006472 |
| nvfp4 | up_proj | 1.011 | 0.1195 | 59 | 0.01998 | 0.02867 | 0.06584 | 0.1289 | 0.02949 |
| nvfp4 | v_proj | 1.143 | 0.09235 | 67.29 | 0.01958 | 0.01345 | 0.03107 | 0.04389 | 2.97e-15 |

<!-- /layers -->

The last two columns are the fraction of energy in the lower half of singular values, median over layers. Each projection family has its own input width and spectrum. Sparse coordinate jumps can produce high stable rank compared with a master update dominated by a few modes, while leaving many small singular values negligible. Effective rank and stable rank thus answer different questions. Full-matrix spectra of W before/after nearly overlap at this step size. The **difference matrix** exposes the distortion.

![Spectra of a representative 50M MLP matrix and its actual one-step updates](../../results/forensics/pilot_spectra.png)

### Independent one-decision experiment and scale intervention

In a second experiment I gave each SFT a real chess prompt, the end-of-thinking marker, the correct piece and source square, and asked for the target-square token. Eight fixed prompt contexts supplied G=8 one-token draws each. Another eight contexts were held out. This deliberately denser reward gives a different gradient from a whole chess solution. Samples came from the full scorer, so the initial likelihood ratio was exactly one. The one-step weight distortion therefore persists without cached/full mismatch. Post-update scores from the eager caches matched a freshly loaded copy on the checked batch for all six checkpoints.

<!-- probe -->

| fresh update | wins per group /8 | master Δ norm | Δ/NV error | NV code flip % | native value change % | native Δ / master Δ | cos(native, master) | erank master/d | erank native/d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_bf16 | 2/2/5/1/0/1/3/8 | 0.03432 | 0.002206 | 0.1259 | 13.88 | 4.595 | 0.2174 | 0.6903 | 0.8585 |
| 10m_9.2B_nvfp4 | 0/0/8/2/1/0/7/8 | 0.03422 | 0.000871 | 0.1049 | 0.1798 | 83.48 | 0.02026 | 0.6602 | 0.293 |
| 20m_11B_bf16 | 0/0/0/2/6/1/1/0 | 0.04515 | 0.001969 | 0.1108 | 12.57 | 4.872 | 0.2055 | 0.606 | 0.7868 |
| 20m_11B_nvfp4 | 1/0/6/0/0/0/8/0 | 0.04486 | 0.0007964 | 0.09392 | 0.6964 | 75.84 | 0.01902 | 0.5973 | 0.2721 |
| 50m_9.2B_bf16 | 2/3/8/6/1/3/7/8 | 0.06847 | 0.00185 | 0.1034 | 11.94 | 5.008 | 0.1997 | 0.7089 | 0.914 |
| 50m_9.2B_nvfp4 | 5/1/6/3/1/1/8/8 | 0.06826 | 0.001242 | 0.1102 | 0.5244 | 59.77 | 0.02053 | 0.7077 | 0.4366 |

<!-- /probe -->

Across the three model sizes this update increased mean log probability of the target token on its eight training contexts by **0.576, 1.264 and 0.319 nats for BF16**, versus **0.146, 0.523 and 0.131 for NVFP4**. On the eight held-out contexts, full-distribution KL was larger for NVFP4 at every size (**0.132, 0.237, 0.056** versus **0.013, 0.084, 0.016**). Changes in held-out target probability had mixed signs. A larger distributional change therefore coexists with a smaller improvement on the training targets in this explicitly limited task.

At 50M the normalized master effective ranks are approximately **0.709 BF16 and 0.708 NVFP4** in this task. The forward-weight update effective ranks separate to **0.914 and 0.437**. At 10M and 20M the NVFP4 forward updates have still smaller normalized effective rank. This argues against a uniformly low-rank **master gradient** explanation. On the NVFP4 grid, a tiny continuous step produces an anisotropic, largely orthogonal decoded step. A larger model retains the phenomenon. The task has a small sample and independently sampled actions per policy, so its ranks measure the geometry of these updates.

I replayed that same measured master displacement at 0.1×, 1× and 10× on each native grid and recomputed the decoded update with the SFT scales held fixed. Multipliers operate on the recorded displacement and do not simulate retraining. Energy fractions for changing scales and codes can overlap.

<!-- scales -->

| NV parent | live flip % | fixed-scale flip % | energy on E4-changing blocks % | energy on changed codes % | live amp | fixed amp | cos 0.1× | cos 1× | cos 10× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10m_9.2B_nvfp4 | 0.1049 | 0.08429 | 21.09 | 94.27 | 83.48 | 74.08 | 0.006641 | 0.02026 | 0.06267 |
| 20m_11B_nvfp4 | 0.09392 | 0.07379 | 24.27 | 92.83 | 75.84 | 65.79 | 0.006154 | 0.01902 | 0.05908 |
| 50m_9.2B_nvfp4 | 0.1102 | 0.08713 | 26.62 | 92.01 | 59.77 | 51.13 | 0.006584 | 0.02053 | 0.06353 |

<!-- /scales -->

Holding scales fixed reduces some extra transitions, yet the fixed-scale update alone still has a large norm amplification. Increasing the step across a wider fraction of a cell increases angular alignment here. This makes grid-relative step tuning falsifiable. Simply raising LR also increases divergence and can make a reward-trained policy worse. A tuning experiment must compare reward at matched realized policy KL. [Grid intervention](../../scripts/forensics/scale_intervention.py)

## Audit of the production pipeline

**1. Establish the deployed code.** The stored Stage 1 archive carries git commit `e4a0be98ebef856886ec26bcb1800e78f4b242b7`. The Stage 2 v2 archive carries `af8bfb8f86d9b5ee050afe0a5fbb326bc58acf5e`. Their SHA-256 prefixes are `cf7ecab6f2fc256b` and `37623b61935cdbef`. I downloaded all 17 available per-run YAML configs. Each specifies G=8, lag zero, 16-row actor microbatches, token-mean reduction, LR 10⁻⁵, AdamW decay 0.01, PPO clip 0.2, low-variance reference KL at 0.001, and eager dynamic-cache rollout. The 20M/11B BF16 YAML was absent. [Resolved settings by run](../../results/forensics/stage1_configs.csv) The archive does not establish that every VM executed an unmodified copy of every file. The Stage 1 evaluator in particular uses `dtype=` on a Transformers version expecting `torch_dtype=`. Local reproduction of that loader issue is documented. A completed full evaluation implies a working runtime or repair. The evaluator revision for each recovery cannot be inferred from the receipts. [Stage 1 worker](../../scripts/stage1_rl/worker.sh) · [Prior evaluator reproduction](perf_audit_stage2_bugs.md)

**2. Follow a sampled action to the loss.** The historical HF path evaluated the shared model with a dynamic KV cache, no compiled decode, no static cache, no compaction, temperature one, top-k zero and top-p one. FP32 log-softmax of the generated scores supplied the sampled token's old log probability. The multi-turn controller restored sorted rows, appended opponent tokens as context, and excluded them from the policy loss. The trainer copied the logged behavior probability into `old_log_probs`. The actor recomputed current log probabilities teacher-forced over padded full sequences with explicit positions and the FP32 LM head. The PPO ratio is exp(clamp(current−old, −20, 20)), with clip width 0.2. Reference low-var KL instead uses ref−current, an exponential, and an integrand clamp. Behavior k3 is calculated separately in double precision, before updating the weights. Shared parameter versions at lag zero guarantee consistent parameters, not identical conditional distributions across those forwards. [Rollout](../../rl/verl/workers/rollout/hf_rollout.py) · [Multi-turn assembly](../../rl/verl/workers/fsdp_workers.py) · [Trainer](../../rl/verl/trainer/ppo/ray_trainer.py) · [Loss definitions](../../rl/verl/trainer/ppo/core_algos.py)

**3. Inspect storage, STE, and reductions.** The local worker loads FP32 masters, constructs AdamW, keeps parameter updates in FP32, and asserts exactly one successful optimizer update per rollout. It multiplies the 16-prompt minibatch by G=8. The eight microbatches of 16 trajectories have token means averaged with equal microbatch weight. Long trajectories therefore have different effective weighting than in a single global token mean. GRPO normalizes by prompt UID before broadcasting onto policy tokens. A nonzero token-weighted advantage mean need not indicate an incorrect group mean. Every Stage 1 recorded gradient norm was below the 1.0 norm clip. In the default RL surrogate, the activation, master-weight surrogate and incoming gradient operands are BF16-rounded and the backward matrix products use FP32. The SFT manifest specifies BF16 backward for its NVFP4 recipe. The term “E2E NVFP4” here refers to the projection forward recipe with quantized weights **and activations**, while the head, master parameters, optimizer, reductions and backward use other precisions. [Local worker](../../rl/verl/workers/local_chess_workers.py) · [Actor](../../rl/verl/workers/actor/dp_actor.py) · [Projection precision](../../llm_tokens/chess/projection_precision.py)

**4. Inspect eager caches and kernels.** Eager weight caching checks parameter identity and mutation version. Activations are cached by identity, pointer, version, shape, strides and dtype where applicable. The historical fixed-address refresh path is gated on compiled decoding, which the Stage 1 worker disabled. The Stage 1 QKV fusion setup was subsequently revised and some historical child forwards were overwritten during module traversal. That can change kernel organization and speed. The historical Triton path makes contiguous token rows and uses per-token outer activation scaling and block-16 E4M3 rounding. The fresh-load parity check and successful CPU frozen-path reproduction materially lower the priority of a stale buffer or a Triton-only bug as a complete explanation. CUDA fused RMSNorm/SwiGLU, SDPA and exact production kernel-boundary parity still require direct GPU replay. [Triton quantizer](../../llm_tokens/chess/triton_quant.py) · [Changes between deployment revisions](perf_audit_rollout_fixes.md)

**5. Check preprocessing, reward and scoring.** All 18 SFTs have identical SHA-256 hashes for the tokenizer code, vocabulary and tokenizer config, file by file. The deployed wrapper tries PGN parsing for individual LAN opponent replies. Against explicit LAN tokenization, **25/81,952** training reply occurrences and **2/2,800** benchmark occurrences differ. None encode to empty. All 1,024 sampled training prompts matched the explicit LAN oracle. This is a real shared edge case. Its observed incidence is too small to support blaming it for the headline gap. The reward requires an extracted move at each environment call and exact agreement with the solution sequence. The full evaluator computes pass@8 from the maximum of the eight binary outcomes per puzzle. Logs alone cannot separate malformed answers from abandoned generation at every failure. [Token audit](../../results/forensics/token_audit.json) · [Reward function](../../rl/verl/reward_function_multiturn.py) · [Full evaluation](../../scripts/chess_grpo/eval_full_benchmark.py)

I independently reapplied the archived benchmark-exclusion rule to all 62,288 RL training records and all 1,484 benchmark puzzles. **Zero training rows matched** the available benchmark IDs or normalized FEN keys. Every benchmark puzzle and game ID was distinct. The RL train parquet carries no game IDs, limiting the cross-split game check. The deployed log independently records zero exclusions and 62,205 training rows after prompt-length filtering. This addresses RL-train overlap with the evaluation inputs. Direct overlap with the original pretraining or SFT corpora is a separate question. [Overlap audit](../../results/forensics/overlap.json)

**6. Verify exports and resumes.** The 18 local full evaluations, 306 scheduled B34 observations including step zero, and **14,400** distinct Stage 1 updates reconstruct the terminal trajectories. The local extraction identifies 446 repeated metric rows, one malformed JSONL record in 20M/11B NVFP4, two BF16 runs logging step 801 after an 800-step endpoint, and a malformed 20M/11B BF16 completion receipt. That last run has an 800-step log and scored final evaluation. The final-lineage policy-token counts reconcile across the two logs. I discarded abandoned suffixes, before/after-resume validation duplicates, and metrics past the evaluated checkpoint. A restarted validation changes subsequent validation RNG progression. The legacy completion script also permits a completion receipt when the optional final evaluation is skipped. All 18 Stage 1 full-evaluation files here exist. [Local extraction audit](../../results/pavel_repro/extraction.json) · [Lineage-aware analysis](../../scripts/forensics/curves.py)

**7. Reconcile W&B with the source data.** An unfiltered `wandb.Api().runs` scan followed by unsampled `scan_history` on every run yielded **29 runs and 13,667 rows**. Eight pretrain runs have 44 rows, one SFT table run has one row, and 20 RL uploads have 13,622 rows. Three identically named 20M/11B NVFP4 uploads contain only step zero. The other 17 names have training histories. Among diagnostic scalars on in-range overlapping steps, **162,728** agree and **472** differ at rtol 10⁻⁶, atol 10⁻⁸. The discrepancies are concentrated in 10M/9.2B NVFP4 and 20M/1.1B NVFP4, including 52 policy-token counts. W&B also retains two past-endpoint rows. The uploader mirrors local summaries and metrics. These uploads are neither additional training seeds nor a complete source of diagnostics. I used the terminal-lineage console/JSONL data for the quantitative comparisons, and preserved the linked 18-row SFT table, inventories and all raw W&B history locally. [W&B inventory](../../results/forensics/wandb_inventory.csv) · [Uploader](../../scripts/upload_to_wandb.py)

## Earlier GRPO experiments test the generality of the result

I inspected **327 object generations** across six earlier GRPO prefixes, downloaded the 16 binary bundles at their recorded GCS generations and inspected all **7,064** regular members, including nested archives. No earlier learner weights were present. The two additional ambiguous sibling bundles had 455 files and an identical uint16 pretraining token array. The earlier worker scripts required a local learner for scoring and uploaded the evaluation and training records. Those records support an independent test of how general the apparent penalty is. [Object inventory](../../results/forensics/earlier_grpo_gcs_objects.csv.gz) · [Archive contents](../../results/forensics/earlier_grpo_archive_members.csv.gz) · [Search and provenance](../../results/forensics/earlier_grpo_inventory.json)

| 160-step experiment, lag zero | B34 pass@1 at SFT → RL, BF16 | B34 pass@1 at SFT → RL, NVFP4 | BF16 gain pp | NVFP4 gain pp |
| --- | --- | --- | --- | --- |
| Earlier short recipe | 14.44% → 14.05% | 12.39% → 13.40% | −0.38 | +1.01 |
| Earlier long recipe | 8.40% → 9.91% | 4.98% → 8.33% | +1.51 | +3.36 |

Both earlier training datasets contain **1,024** rows, compared with 62,288 in the current RL parquet. On the long recipe the first-step k3 values were **0.0000645 for BF16, 0.001279 for E4M3, and 0.01570 for NVFP4**. Despite its much larger mismatch, NVFP4 gained **7.11 points overall** versus BF16's **4.71**. On B34 its pass@8 rose **21.62%→27.57%**, while BF16 fell **34.41%→29.91%**. The NVFP4 policy began weaker and still finished behind BF16 on pass@1. These records rule out a universal ordering of RL gains by precision. They leave the strong finite-budget gap on the current high-budget 50M experiment intact. [Paired evaluations from earlier GCS generations](../../results/forensics/earlier_grpo_lag0.csv)

## Stage 2 changes the interpretation

<!-- stage2 -->

| completed run | initial B34 % | final B34 % | overall @1 % | overall @8 % | k3 | ESS/N | zero groups % | late length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20m_bf16_lag16 | 0.5415 | 4.032 | 7.893 | 22.98 | 0.02005 | 0.9202 | 72.19 | 440.6 |
| 20m_nvfp4_lag16 | 1.444 | 1.712 | 4.835 | 16.58 | 0.02968 | 0.9134 | 69.19 | 581.1 |
| 50m_bf16_lag2 | 6.859 | 13.15 | 25.91 | 47.98 | 0.0001079 | 0.9998 | 39.88 | 449.8 |
| 50m_bf16_lag32 | 6.859 | 10.16 | 19.33 | 44.14 | 0.01127 | 0.9536 | 36.11 | 445.1 |
| 50m_bf16_lag4 | 6.859 | 13.56 | 25.61 | 48.45 | 0.0001695 | 0.9997 | 40.2 | 470.3 |
| 50m_bf16_lag64 | 6.859 | 10.14 | 20.56 | 46.36 | 0.00554 | 0.9812 | 35.42 | 340.7 |
| 50m_mismatch_lag0 | 3.61 | 0.1126 | 0.2695 | 1.685 | 0.4586 | 0.3123 | 97.15 | 57 |
| 50m_mismatch_lag4 | 3.61 | 0.04505 | 0.05896 | 0.4043 | 0.3828 | 0.4774 | 96.08 | 8.826 |

<!-- /stage2 -->

The mismatch condition starts with the **BF16 SFT** and a BF16 learner scored through an **NVFP4 behavior policy**. Stage 2's v2 evaluator also uses the configured **rollout precision** for final scoring. Lag 0 and lag 4 begin with the same step-one k3, **0.13557**, and finish at overall pass@1 of **0.270% and 0.059%**. Their late response lengths collapse, especially at lag 4. A small clipping fraction becomes uninformative when almost every prompt group has zero advantage. These experiments confound behavior precision, training distribution and evaluation precision. They demonstrate that naively switching precision on a BF16-trained policy can be catastrophic. They do not isolate the final BF16 learner's competence under BF16 evaluation.

20M BF16 lag 16 attains 4.03% B34 versus 5.61% at lag zero, with mean k3 **0.02005** versus **0.000123**. At 20M NVFP4 lag 16, B34 is **1.71%** versus **2.21%** at lag zero, while overall is **4.83%** versus **4.49%**. Its mean k3 at lag 16 is **0.02968**, versus **0.02654** at lag zero. Lag changes outcomes differently across tiers and initializations. At 50M BF16, **lag 2** attains **13.15% B34 and 25.91% overall**, with mean k3 **0.000108**. The matched Stage 1 baseline is 14.01% and 25.51%. BF16 lag 4 finished at **13.56% B34 and 25.61% overall**, with mean k3 **0.000170**. This small lag preserves comparable overall performance in the available runs. The 50M BF16 lag 64 endpoint attains **10.14% B34 and 20.56% overall**, above the native NVFP4 lag-zero endpoint despite using stale behavior. Version lag alone fails to order the outcomes. The lag-4 B34 result is slightly higher than lag 2 despite a larger mean k3. BF16 lag 32 and 64 finish almost tied on B34 (**10.16% and 10.14%**), even though lag 32 has roughly twice the mean k3 (**0.01127 versus 0.00554**). Over their last 100 updates the logged version differences were exactly 32 and 64; the corresponding mean k3 values were **0.01677 and 0.00853**. The dynamics of the intervening updates affect the realized policy discrepancy. At the larger shifts, lag 64 and mixed rollout precision coincide with lower endpoints. Precision, the direction of mismatch and the training data distribution also vary, preventing a causal conversion from token k3 to lost reward. Cross-stage comparisons also span code revisions. Stage 2 is a fixed-version-lag experiment with a synchronous local worker. The December 10 snapshot contained eight completed runs, covering **5,200 learner updates**, with both a GCS completion object and a final evaluation at the 05:41 UTC inventory. [Stage 2 conditions](../../scripts/stage2_lag/launch_stage2.py) · [Endpoint measurements](../../results/forensics/endpoints.csv)

### Four 50M trajectories at the same training age

The two precision-specific SFTs each seed both lag zero and lag two. Every online evaluation in this comparison draws one answer on each of 554 B3–B4 puzzles. Training metrics are arithmetic means over updates 1–400, with 16 reward groups per update. Probe drift is the logged relative L2 change of logits on the fixed diagnostic prompt.

| 50M run | B34 hits at 350 | B34 hits at 400 | legal first move % at 400 | correct first move % at 400 | train reward | mean k3 | zero-advantage groups % | mean probe drift % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 lag 0 | 64 | 70 | 91.88 | 35.38 | 0.3503 | 0.000073 | 39.36 | 0.384 |
| BF16 lag 2 | 76 | 77 | 90.25 | 37.18 | 0.3541 | 0.000109 | 38.56 | 0.382 |
| NVFP4 lag 0 | 52 | 52 | 78.34 | 27.26 | 0.2982 | 0.016225 | 37.69 | 6.098 |
| NVFP4 lag 2 | 61 | 55 | 78.70 | 27.44 | 0.2945 | 0.016650 | 36.73 | 6.058 |

Both lags separate the precisions on complete puzzle solves, first-move legality, correct first moves, training reward and policy drift. Every arm had at least one mixed-reward group on each of its 400 updates. NVFP4 had *fewer* zero-advantage groups at both lags. Sparse group feedback alone cannot account for its weaker 50M trajectory here. At step 300 the scheduled and restored-checkpoint evaluations gave **63 and 72** successes for BF16 lag zero, and **58 and 68** for NVFP4 lag two. This quantifies the variability of an individual one-draw observation. The fall from 61 to 55 hits between NV350 and NV400 is insufficient evidence for a loss of competence. [Matched training windows](../../results/forensics/lag2_matched_windows.csv) · [Online counts](../../results/forensics/lag2_matched_validation.csv) · [Repeated evaluations](../../results/forensics/lag2_matched_repeated_validation.csv) · [Immutable source generations](../../results/forensics/lag2_matched_sources.json)

## Decisive next experiments

| Priority | Intervention | What would change the conclusion |
| --- | --- | --- |
| 1 | Branch the **same 50M NVFP4 SFT** into four runs crossing weight and activation precision in RL. Make rollout, learner and reference use the declared precision consistently. Re-evaluate every endpoint in its training precision and in the common native NVFP4 deployment condition. Use paired prompt streams and multiple independent training seeds. | If BF16 activations with NVFP4 weights restore most reward and remove pre-update k3, activation sensitivity is a major causal contributor. If replay parity improves but reward stays low, the weight update or the inherited SFT becomes the stronger explanation. |
| 2 | Save real rollouts with prompt and response IDs, positions, masks and behavior logits. On a separate authorized A100 allocation, score identical tokens under cached and full SDPA, compare at the first differing layer, then vary batch shape, fused norms, SwiGLU and attention backend one at a time. Include same-path repeat and all-BF16 controls. | Locate the earliest reproducible difference and test whether a numerically matched scorer fixes the initial PPO ratio. Replacing the denominator with the learner's detached logp is a diagnostic that forces ratio one. It also changes behavior-policy correction. |
| 3 | Starting from the same native SFT, run a bounded grid-relative LR sweep and a weight-only stochastic-rounding or error-feedback arm. Keep activation precision fixed. Include decay-on/off and zero-reward-gradient controls using exactly the same prefixes. At steps 0, 1, 10, 50, 200 and final, retain FP32 weights and token-aligned logits. Measure code occupancy, scale movement, update cosine, gradient dot effective update, and reward at matched policy KL. | More flips alone provide weak evidence. Higher reward with higher directional fidelity at comparable policy drift would support a weight-update bottleneck. Frozen scales separate scale jumps from within-block thresholds. The decay intervention tests whether nominally inactive updates destabilize the policy during long stretches of sparse reward. |
| 4 | Cross SFT parent with RL forward precision. Match actual pretraining tokens, architecture, embedding tying, effective RoPE frequencies, backward recipe and seeds in a controlled replication. Evaluate each SFT on the whole B1–B5 benchmark with repeated draws. | A gap that follows the SFT parent under a common RL recipe implicates initialization or earlier training. A gap following RL activation precision on both parents implicates RL numerics. |
| 5 | Record paired puzzle IDs and all eight successes, parsed moves, legality, cap hits, per-group win histogram, tokenwise log-ratios by advantage sign, learner/reference KL gradient norms and per-trajectory ESS. Repeat with a larger G or a token budget that balances active groups, holding total generated tokens fixed. | Recover exact within-group variance and distinguish first discovery, repeat success, invalid answers and credit assignment. This tests the sparse-feedback explanation where it is strongest, at 10M and 20M. |
| 6 | Repeat the high-budget endpoints across seeds and extend only after the controls above. Archive versioned learners, optimizer state, configuration, deployed code hash, evaluator hash and per-puzzle scores alongside the existing metrics. | Paired evaluation and preserved trajectories make a fitted ceiling and a historical final-weight comparison separately testable. |

## Reproduction and data locations

The checkpoint inventory records 18 pretraining parents, 18 SFT exports, six complete new chess-pilot parameter sets and six projection-only one-decision exports, including source, size, dtype and SHA-256. I inspected 1,008 projection matrices for the parent-to-SFT transitions and 336 for each set of six fresh updates. [Checkpoint inventory](../../results/forensics/checkpoint_inventory.csv) · [Historical Stage 1 object generations](../../results/forensics/stage1_versions.txt) · [W&B artifact inventory](../../results/forensics/wandb_artifacts.json)

Across the ten real-learner transitions, all 1,680 master and decoded update spectra reproduced the corresponding direct squared norms to maximum relative error **6.2×10⁻⁷**. The four production learners have independent input receipts. Each link includes the complete SHA-256, precision, version, snapshot IDs and matching SFT hash.

| 50M lag-2 learner | Update | Bytes | SHA-256 prefix |
| --- | --- | --- | --- |
| BF16 | 550 | 1,134,867,969 | [068e43f5e11cadc93c96](../../results/forensics/stage2_learners/50m_bf16_lag2/global_step_550/inventory.json) |
| BF16 | 600 | 1,134,867,969 | [f702b091f65f5e3af39e](../../results/forensics/stage2_learners/50m_bf16_lag2/global_step_600/inventory.json) |
| NVFP4 | 350 | 1,135,216,964 | [10d272e9736a0347b207](../../results/forensics/stage2_learners/50m_nvfp4_lag2/global_step_350/inventory.json) |
| NVFP4 | 400 | 1,135,216,964 | [eeea43c12fa6e6328ec0](../../results/forensics/stage2_learners/50m_nvfp4_lag2/global_step_400/inventory.json) |

The archive objects total **66.53 GB** in decimal units. The analysis directory contains the scripts, and the results directory includes the tables, per-matrix statistics, SVD arrays and figures. Downloads, raw API histories, deserialized model files and fresh pilot checkpoints are under `/tmp/forensics_ckpts/`. Downloads use GCS `storage ls` and inbound `storage cp`. Pavel parents use the pinned HF revision `febdb56dda84459f7d0056581b22ace1f03df7d6`. The unsampled W&B history and the console-plus-JSONL reconstruction of every included update are also preserved in the repository. For the follow-up, I used only inbound, bandwidth-limited SCP from the two authorized lag-2 VMs, using their internal IPs and the existing SSH key. The installed Cloud SDK’s plain/internal-IP mode raises an exception during its preliminary host check; the copy script executes the exact OpenSSH command rendered by its dry run. All analysis and checksum verification ran locally. [Scripts](../../scripts/forensics) · [Results](../../results/forensics) · [W&B SFT table](../../results/forensics/wandb_sft_table.json) · [All W&B rows](../../results/forensics/wandb_history.jsonl.gz) · [All update metrics](../../results/forensics/step_metrics.csv.gz) · [Source checksums](../../results/forensics/source_sha256.json)

From the repository root, the following sequence regenerates the analyses. A second W&B API check at 05:34 UTC returned the same 29 run IDs and the same last history steps as the full export. The live API and Stage 2 listing can gain runs over time. Use the saved inventories for a fixed snapshot. The local CPU environment used Python 3.10.12, PyTorch 2.14.1+cpu, Transformers 4.51.3, NumPy 1.26.4, SciPy 1.15.3, pandas 2.3.3, PyArrow 25.0.1, python-chess 1.999, safetensors 0.8.0 and Matplotlib 3.10.9. The API export used W&B 0.30.0. Limit BLAS threads when repeating SVD on this machine.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python scripts/forensics/fetch.py --all-sft
python scripts/forensics/wandb_history.py
python scripts/forensics/curves.py
python scripts/forensics/paired_bounds.py
python scripts/forensics/weights.py
python scripts/forensics/audit_inputs.py
python scripts/forensics/overlap.py
python scripts/forensics/policy_probe.py
names=(10m_9.2B_bf16 10m_9.2B_nvfp4 20m_11B_bf16 20m_11B_nvfp4 50m_9.2B_bf16 50m_9.2B_nvfp4)
python scripts/forensics/chess_pilot.py "${names[@]}"
python scripts/forensics/weights.py --transition probe --names "${names[@]}"
python scripts/forensics/weights.py --transition chess_pilot --names "${names[@]}"
python scripts/forensics/scale_intervention.py 10m_9.2B_nvfp4 20m_11B_nvfp4 50m_9.2B_nvfp4
python scripts/forensics/activation_trace.py
python scripts/forensics/rope_probe.py
python scripts/forensics/update_logits.py
python scripts/forensics/decay_control.py
python scripts/forensics/decay_control.py --activation bf16
python scripts/forensics/ratio_gradient.py 50m_9.2B_nvfp4 50m_9.2B_bf16
python scripts/forensics/provenance.py
python scripts/forensics/tables.py
python scripts/forensics/figures.py
```

The archive and production-learner extensions run from the same environment. The pinned archive manifests and the four saved learner inventories identify the specific inputs. Three-snapshot rings contain consecutive update versions. The checkpoint paths in the commands point to the recovered files in local scratch.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd scripts/forensics
python pretrain_archive_inventory.py
python pretrain_aliases.py
python pretrain_resume_lineage.py
python pretrain_legacy.py
python pretrain_transition.py anneal
python pretrain_transition.py sft
python pretrain_block_trace.py
python pretrain_coverage.py
python pretrain_schedule_logits.py
python earlier_grpo.py --saved-inventory
python matched_lag2_curves.py --use-cached --through 400

cache=/tmp/forensics_ckpts/stage2_learners
for pair in 'nvfp4 350' 'nvfp4 400' 'bf16 550' 'bf16 600'; do
    read -r precision step <<< "$pair"
    file="$cache/50m_${precision}_lag2/global_step_${step}/actor/learner.pt"
    python saved_learner.py "$file"
    python saved_learner_dynamics.py "$file"
done
for pair in 'nvfp4 400' 'bf16 600'; do
    read -r precision step <<< "$pair"
    file="$cache/50m_${precision}_lag2/global_step_${step}/actor/learner.pt"
    previous="$cache/50m_${precision}_lag2/global_step_$((step-50))/actor/learner.pt"
    python saved_learner.py "$file" --previous "$previous" --window-only
done
for pair in 'nvfp4 350' 'nvfp4 400' 'bf16 600'; do
    read -r precision step <<< "$pair"
    python learner_grid_controls.py "$precision" "$step"
    python learner_policy.py "$precision" "$step"
done
for step in 350 400; do
    python learner_policy.py nvfp4 "$step" --activation bf16
    python learner_policy_factorial.py "$step"
done
python learner_policy_concordance.py
python learner_policy_window.py
python learner_moment_alignment.py
python saved_learner_figure.py --nv-step 400 --bf-step 600
python real_learner_tables.py
```

For the layer-0 interventions, run `saved_mlp_concentration.py`, `saved_mlp_channels.py`, `saved_mlp_activity.py` and `saved_mlp_lesion.py` with the corresponding local learner path. Per-checkpoint inventories are in [the learner result directories](../../results/forensics/stage2_learners). The exact inbound copy operation and integrity checks are recorded in [the acquisition script](../../scripts/forensics/copy_lag2_learner.py).

The finite-budget Stage 1 conclusions use its own evaluation and training records. The conditional-logit interventions use saved tensors and the archived software on CPU. Establishing how much reward each mechanism costs requires training from the same SFT with the operand precisions crossed and rewards evaluated under a shared deployment condition.
