#!/usr/bin/env bash
set -euo pipefail

mode="${1:?precision}"
data="$(realpath "${2:?data directory}")"
work="$(realpath -m "${3:?output directory}")"
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export PYTHONPATH="$root:$root/rl${PYTHONPATH:+:$PYTHONPATH}"
export PJRT_DEVICE=TPU WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset XLA_USE_BF16 XLA_DOWNCAST_BF16
mkdir -p "$work"
exec 9>"$work/worker.lock"
flock -n 9
python_lib="$(python -c 'import sys; print(sys.base_prefix + "/lib")')"
export LD_LIBRARY_PATH="$python_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

publish_stage() {
    local stage="$1"
    printf 'NEON_STAGE %s\n' "$stage"
    date -u +'%FT%TZ' > "$work/$stage.done"
    if [[ -n "${NEON_RESULTS_GCS:-}" ]]; then
        gcloud storage cp --quiet "$work/$stage.done" "$NEON_RESULTS_GCS/$stage.done"
    fi
}

python - <<'PY'
from torch_xla import runtime
assert runtime.device_type() == "TPU" and runtime.global_runtime_device_count() == 4
PY

pretrain_config="$root/pretraining/config/configs/6p5e18/20m_alpha0.050.yaml"
pretrain_model="$work/pretrain/base/final"
if [[ ! -s "$work/pretrain.done" || ! -s "$pretrain_model/config.json" || ! -s "$pretrain_model/model.safetensors" ]]; then
    accelerate launch --tpu --num_processes 4 --main_training_function main \
        pretraining/scripts/train/train_hf.py --config "$pretrain_config" \
        --data_dir "$data/pretrain" --output_dir "$work/pretrain" --override \
        "training.forward_precision=$mode" 'training.batch_size=8' \
        'training.gradient_accumulation_steps=1' 'training.log_interval=16' \
        'training.num_workers=0' 'training.persistent_workers=false' 'training.experiment_name=base' \
        'data.pretrain_tokens=6291456' 'data.eval_holdout=0' 'data.eval_txt_files=[]'
    publish_stage pretrain
else
    printf 'NEON_RESUME pretrain %s\n' "$pretrain_model"
fi

sft_config="$root/sft/config/configs/qwen_multiturn_sft/sft_config_multi_path_2048.yaml"
accelerate launch --tpu --num_processes 4 --main_training_function main \
    sft/scripts/train/run_sft.py --config "$sft_config" \
    --pretrained-model "$pretrain_model" --train-files "$data/cot/*/*.json*" --block-size 512 \
    --override "training.forward_precision=$mode" "training.save_dir=$work/sft" \
    'training.num_workers=0' 'training.persistent_workers=false' 'training.prefetch_factor=null' \
    'training.gradient_accumulation_steps=1' 'training.save_interval=100000' \
    'data.eval_holdout=0' 'training.pretrained_weights=null'
mapfile -t sft_checkpoints < <(find "$work/sft" -path '*/final/config.json' -print)
if [[ "${#sft_checkpoints[@]}" -ne 1 ]]; then
    printf 'Expected exactly one completed SFT checkpoint\n' >&2
    exit 1
fi
sft_model="$(dirname "${sft_checkpoints[0]}")"
publish_stage sft

for lag in 0 4 16; do
    mkdir -p "$work/rl/lag-$lag"
    python -m verl.trainer.main_ppo "hydra.run.dir=$work/rl/lag-$lag/hydra" \
        trainer.device=xla trainer.n_gpus_per_node=1 trainer.nnodes=1 \
        'trainer.logger=[console]' trainer.total_training_steps=48 trainer.total_epochs=2 \
        trainer.val_before_train=False trainer.test_freq=48 trainer.save_freq=16 \
        "trainer.default_local_dir=$work/rl/lag-$lag" \
        "+trainer.chess_diagnostics_jsonl=$work/rl/lag-$lag/diagnostics.jsonl" \
        +actor_rollout_ref.actor.chess_diagnostics=True \
        "data.train_files=$data/rl-train.parquet" "data.val_files=$data/rl-eval.parquet" \
        "+data.benchmark_exclude_files=['$data/benchmark/*.parquet']" \
        data.train_batch_size=4 data.max_prompt_length=288 data.max_response_length=128 \
        data.filter_overlong_prompts_workers=1 ++data.dataloader_num_workers=0 +data.use_multiturn=True data.trust_remote_code=True \
        +data.use_chat_template=False ++data.seed=42 \
        "actor_rollout_ref.model.path=$sft_model" \
        actor_rollout_ref.model.trust_remote_code=True \
        "++actor_rollout_ref.model.forward_precision=$mode" \
        actor_rollout_ref.model.use_remove_padding=False \
        actor_rollout_ref.actor.ppo_mini_batch_size=4 actor_rollout_ref.actor.ppo_epochs=1 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.actor.use_torch_compile=False actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.optim.lr=1e-5 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.rollout.name=hf actor_rollout_ref.rollout.mode=sync \
        actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 ++actor_rollout_ref.rollout.seed=42 \
        actor_rollout_ref.rollout.max_model_len=416 +actor_rollout_ref.rollout.xla_response_pad=144 \
        +actor_rollout_ref.rollout.xla_decode_batch=32 "++actor_rollout_ref.rollout.policy_lag=$lag" \
        actor_rollout_ref.rollout.interactive_mode.enable=True actor_rollout_ref.rollout.thinking_mode.enable=True \
        algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
        reward_model.reward_manager=batch \
        "custom_reward_function.path=$root/rl/verl/reward_function_multiturn.py" \
        custom_reward_function.name=compute_score_batch
    if [[ -n "${NEON_RESULTS_GCS:-}" ]]; then
        gcloud storage cp --quiet "$work/rl/lag-$lag/diagnostics.jsonl" "$NEON_RESULTS_GCS/rl-$lag.jsonl"
    fi
    publish_stage "rl-$lag"
done
