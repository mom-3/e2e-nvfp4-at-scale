# Discovery32 · Does lag improve puzzle coverage under TIS2?

On this panel, adding 64 updates of policy lag changed **which puzzles the learner solved**. With clipped PPO, the lagged learner retained all 14 puzzles solved by the synchronous learner and added three. With TIS2, the lagged learner retained 11 of 17 and added none. This reversal also appears in Pass@8, with substantial uncertainty across puzzles.

## Six matched evaluations

Each arm generated 64 draws on each of the same 32 puzzles, for 12,288 rollouts in total. Coverage counts puzzles with at least one exact solution in 64 draws.

| Arm | Policy | Pass@1 | Pass@8 | Coverage at 64 |
|---|---|---:|---:|---:|
| sft | Clean NVFP4 SFT | 5.76% | 23.29% | 14/32 |
| lag0 | W4A4 PPO, sync | 8.69% | 23.46% | 14/32 |
| lag64 | W4A4 PPO, lag 64 | 8.74% | 31.04% | 17/32 |
| bf16 | BF16 RL, sync | 12.84% | 30.89% | 16/32 |
| A05 | W4A4 TIS2, sync | 10.30% | 30.66% | 17/32 |
| A12 | W4A4 TIS2, lag 64 | 7.86% | 26.49% | 11/32 |

All learners started from the same clean NVFP4 SFT export. The BF16 arm used BF16 for RL and evaluation. Lag refers to the age of the behavior policy during training. Evaluation used the final step 600 learner in each case. TIS2 replaces the clipped policy loss with a token importance weight capped at 2. See the [loss definitions](../../e2e_w4a4_ablation_plan.md) and [full benchmark](../clean_50m_rl/README.md) for context.

## Paired contrasts

| Pass@8 contrast | Difference in percentage points | Paired 95% bootstrap interval |
|---|---:|---:|
| PPO, lag 64 minus sync | +7.59 | [+1.55, +14.13] |
| TIS2, lag 64 minus sync | −4.17 | [−14.04, +5.51] |
| TIS2 lag effect minus PPO lag effect | −11.75 | [−25.90, +2.10] |

Under PPO the three additions were `19CWq`, `0gGN8` and `16KXU`. Under TIS2 the six puzzles solved only at lag 0 were `1Cx1e`, `0yhMg`, `19CWq`, `1HuXy`, `0yWnK` and `0rIri`. Counting immediate checkmates on the first divergent move leaves the coverage counts unchanged.

We resampled puzzles within B3 and B4, preserving the pairing across all arms in each of 10,000 replicates. The intervals condition on these models and sampled draws. The interaction interval includes zero. One training seed and 32 puzzles leave open whether the reversal generalizes or arises from clipping, numerical mismatch or other training dynamics. An unobserved solution in 64 draws may still have positive probability. Coverage alone cannot establish a new strategy.

## Reproduction

Run `python3 scripts/discovery32/verify_results.py` from the repository root. It uses only the standard library and checks [comparison.csv](comparison.csv) against the strict counts in [coverage.json](coverage.json). For a puzzle with w exact hits, Pass@8 is one minus the probability of sampling eight misses without replacement from its 64 draws. We average this estimate over the 32 puzzles. The full benchmark used a different batch shape and its draws are excluded.

The [sampling protocol](../../scripts/discovery32/README.md) specifies the frozen panel, decoding settings and scoring. The TIS2 models came from revision `051fa46`. For A05 and A12, `learner_sha256` identifies the original learner file and `model_hash` identifies the evaluation export. All 135 model tensors in each export matched the original values and dtypes. Raw generations, training state and weights remain private.
