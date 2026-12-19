> **Update 12 Dec 2026 02:16 UTC** — BF16 Sync and B01 resumed separately on education projects. [Continuation and output locations](/home/underfrog/edu-resume-1212/README.md). Keep the original shared-account launchers off.

> **12 Dec 2026 · PAUSED FOR BILLING REVIEW.** GPU runs are unfinished. Keep workers and automatic launchers off pending approval to resume spending. This supersedes earlier restart instructions. See [checkpoint inventory and pending work](/home/underfrog/gpu-pause-20261212/README.md).

# Quant4 research handoff · 11 December 2026, 20:21 UTC

Use this file for current priorities. Earlier handoffs describe historical runs. This synthesis credits work from the saved agent threads, reports, code and experiment receipts. Window names identify workstreams. The previous agent panes were archived locally before consolidation.

## The decision

Test whether the joint quality cost of quantization and policy lag is smaller than the sum of their separate costs. Then measure whether overlap and lower precision reduce total GPU-hours to a common held-out score across pretraining, SFT and RL. Use scaling fits only where the observations support them. Stable RL is a prerequisite. Pause further recipe searches.

For a higher-is-better score R, report the interaction
`[R(quant,L) − R(quant,0)] − [R(BF16,L) − R(BF16,0)]`.
Positive values indicate sub-additive losses on this scale. Report the four scores too. A weak synchronous model can make the interaction look favorable.

## Contributions and limits

- **agy-next** coordinated the [18 synchronous runs](results/stage1_sync_rl_summary.json) and [16 lag runs](results/stage2_async_lag_summary.json). The short WSD job was preempted. The 20M and 50M points at 0.25B and 0.50B tokens remain unverified. Exclude them from fits.
- **forensics** found a +4.71 percentage point interaction on historical 50M B3–B4 pass@1 at lag 64. BF16 fell from 14.01 to 10.14 while NVFP4 rose from 9.48 to 10.32. [Coverage](stage2_coverage_mechanism.md) and [repeat successes](stage2_subadditive_forensics.md) moved differently. [Frozen replay](kl_kernel_root_cause.md) isolated attention shape and FP4 rounding as a source of disagreement. It cannot establish the cause of the reward curve.
- **audit-3** traced a [RoPE base mismatch and evaluation exposure](audit3_apples_and_stage2.md) in historical runs. Keep those runs separate from the clean pilot. See [restart and scoring issues](audit3_bugs_and_rl_perf.md) and the [bounded A100 parity test](gpu_efficiency_bitexact.md). Its roughly 5% training step saving applies to that tested configuration.
- **pilot-50m** preserved the pretraining RoPE base, fixed packed W4A16 projections and added Spot recovery. Branch pilot-50m-clean at 8ce53df merged in db76c96. Clean W4A4 and W4A16 scored 18.48% and 27.94% overall pass@1.
- **codex-quant-rl-research** delivered the [research review](quant_rl_deep_research_report.md), [loss controls](e2e_w4a4_ablation_plan.md) and [precision layouts](scripts/tm50/arms.py). GRPO group advantages are shared. TIS2 replaces the clipped policy loss. Its pass@1 was 26.34% at lag 0 and 19.63% at lag 64, versus 18.48% and 21.66% for clipped GRPO. T03 scored 26.76% and T04 26.68%. These are single-seed [clean overall results](results/clean_50m_rl/README.md). T03 also changes the attention output projection. B01 alone cannot isolate every T03 change.
- **figs-chat** produced the [lag](figures/fig4_async_lag.svg) and [compute](figures/fig5_compute_island.svg) comparisons. Stage 2 simulated staleness using local snapshots. [Transport and throughput projections](scripts/stage2_lag/gb300_roofline.py) need native hardware measurements before claiming GPU-hour savings.
- **pavel-figs** [reconstructed trajectories and tested fit sensitivity](pavel_repro_audit.md). The earlier token-slope intervals include zero. Use the common holdout and show uncertainty before inferring a scaling law or precision ceiling.

## Resume here

1. Keep the existing controllers running. The 16 local terminal evaluations reproduce all three table metrics from tier counts. Under `gs://memorylayers/neon-chess-h100-50m/`, check these prefixes for new complete.json and full_eval.json pairs. Verify step 600, treatment, seed and artifact hashes where present before adding results.
   - `20261210/ablation-50m-m1m2/` at 051fa46. A09 was imported after checking its receipt, learner hash, treatment and evaluation digest. A11 reached step 600 and awaits terminal evaluation. A13 (fixed key extent 2048) was paused for cost at reported step 476 with a step-450 recovery point. Exclude it from terminal comparisons. The controller reads ~/.local/state/ablation-50m-m1m2-20261210/<full-commit>/A13.paused on startup. Preserve that marker on this host and copy it if migrating.
   - `20261210/pilot-50m-clean/` has the BF16 lag-0 reference in progress.
   - `20261211/tm-50m-ablations/` has B01/B02 at e15beb5 and B03 at 4c823f9. B01 protects attention, B02 protects the last two blocks, B03 repeats B01 at lag 64. An earlier discussion in the new session used B03 for an unlaunched inverse layout. Use the committed arm definitions.
2. The controller host has rl-takeover-hourly.timer and separate BF16, B01/B02 and B03 user services. The B01/B02 service resolves HEAD on startup. Pin e15beb5 if recreating it. The A-series controller now runs in the watchdog window of tmux session 6_2 alongside a status display. Preserve that window through A11 completion. Avoid duplicate watchers.
3. Compare B01 with B03 and check B02 against T03. Freeze a stable layout using synchronous results before assessing lag. The clean BF16 lag-64 control is still needed to complete the matched comparison. Keep the objective, evaluation, seed pairing and training budget fixed. Replicate across seeds and scale before generalizing.
4. Benchmark real overlap, transferred bytes, lag distribution and allocated GPU-hours including idle workers. Compare time to shared quality targets and quality at equal budgets. Report unreachable targets and separate post-SFT costs from whole-pipeline totals.
