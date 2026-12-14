#!/usr/bin/env bash
# The Stage 2 GRPO recipe, shared by training and step-zero benchmark configuration.
set -euo pipefail
probe_args=()
if [[ "$PRECISION" == bf16 && "$POLICY_LAG" == 64 ]]; then
    panel="$WORK/repo/results/forensics/stage2_policy/50m_nvfp4_lag2_350_nvfp4/contexts.json"
    test -s "$panel" || { echo "Missing lag probe panel: $panel" >&2; exit 1; }
    probe_args+=("+actor_rollout_ref.actor.chess_lag_probe=$panel")
fi
python -m verl.trainer.main_ppo \
    "hydra.run.dir=$RUN_DIR/hydra" trainer.device=cuda +trainer.local_chess=True \
    trainer.n_gpus_per_node=1 trainer.nnodes=1 'trainer.logger=[console]' \
    "trainer.total_training_steps=600" trainer.total_epochs=100 \
    trainer.val_before_train=True trainer.test_freq=50 trainer.save_freq=50 trainer.max_actor_ckpt_to_keep=2 \
    "trainer.default_local_dir=$RUN_DIR" "+trainer.chess_diagnostics_jsonl=$RUN_DIR/metrics.jsonl" \
    +actor_rollout_ref.actor.chess_diagnostics=True "${probe_args[@]}" \
    "data.train_files=$WORK/data/data/rl-train.parquet" \
    "data.val_files=['$WORK/data/data/benchmark/test_B3.parquet','$WORK/data/data/benchmark/test_B4-checked.parquet']" \
    "+data.benchmark_exclude_files=['$WORK/data/data/benchmark/*.parquet']" \
    data.train_batch_size=16 data.val_batch_size=32 data.max_prompt_length=512 data.max_response_length=1024 \
    data.filter_overlong_prompts=True data.filter_overlong_prompts_workers=8 ++data.dataloader_num_workers=0 \
    +data.use_multiturn=True data.trust_remote_code=True +data.use_chat_template=False ++data.seed=42 \
    "actor_rollout_ref.model.path=$MODEL_DIR" actor_rollout_ref.model.trust_remote_code=True \
    "++actor_rollout_ref.model.forward_precision=$PRECISION" actor_rollout_ref.model.use_remove_padding=False \
    "++actor_rollout_ref.rollout.forward_precision=$PRECISION" \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 +actor_rollout_ref.actor.loss_micro_batch_size=16 \
    ++actor_rollout_ref.model.rope_theta=1000000 ++actor_rollout_ref.model.backward_precision=bf16 \
    actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.use_torch_compile=False actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.name=hf actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.max_model_len=2048 ++actor_rollout_ref.rollout.seed=42 \
    "++actor_rollout_ref.rollout.policy_lag=$POLICY_LAG" actor_rollout_ref.rollout.response_length=1024 \
    ++actor_rollout_ref.rollout.use_static_cache=False \
    ++actor_rollout_ref.rollout.compile_decode=False \
    ++actor_rollout_ref.rollout.compact_interval=0 \
    actor_rollout_ref.rollout.interactive_mode.enable=True actor_rollout_ref.rollout.thinking_mode.enable=True \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
    reward_model.reward_manager=batch "custom_reward_function.path=$WORK/repo/rl/verl/reward_function_multiturn.py" \
    custom_reward_function.name=compute_score_batch "$@"
