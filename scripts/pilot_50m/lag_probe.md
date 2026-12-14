# Paired KL for BF16 Async

Stage 2 enables this diagnostic for PRECISION=bf16 and POLICY_LAG=64.
Package the current source including
`results/forensics/stage2_policy/50m_nvfp4_lag2_350_nvfp4/contexts.json`.
Only puzzle IDs and token IDs are read from that shared panel. Use the clean
50M tokenizer. Check the resolved config for `actor.chess_lag_probe` before launch.

Version t is the learner after update t. On the same metrics.jsonl row,
actor/learner_version is t−1. Starting at t=64 and every four updates,
lag_probe/kl32 and lag_probe/kl64 average KL(π[t−lag] ‖ π[t]) in nats over
the last six positions of each of 16 fixed prompts. Both use full-vocabulary
teacher-forced predictions. The actual rollout lag stays at 64 after warmup.

A negative lag_probe/kl64_minus_32 means the older policy was closer on
average. lag_probe/puzzles_kl64_lt_32 counts puzzles with that ordering.
The 135 pairs through step 600 overlap in time and share prompts. They
describe one trajectory and cannot establish a causal effect of training
with a different lag.

Resume requires a learner.pt with the matching panel and prediction history.
