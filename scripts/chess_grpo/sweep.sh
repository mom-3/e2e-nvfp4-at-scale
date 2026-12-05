#!/usr/bin/env bash
set -euo pipefail

selection="${1:?precision}"
prefix="${2:?GCS results prefix}"
work="${3:?working directory}"
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
export PATH="$work/venv/bin:$PATH" PYTHONPATH="$root:$root/rl" PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
steps=48

publish() {
    local file="$1" destination="$2"
    [[ ! -s "$file" ]] || gcloud storage cp --quiet "$file" "$destination"
}

parallelism="${GRPO_MAX_CONCURRENT:-2}"
[[ "$parallelism" =~ ^[12]$ ]] || { echo "Expected one or two concurrent arms" >&2; exit 2; }
archived="$(gcloud storage ls --recursive "$prefix/")"

publish_complete() {
    publish "$run/metrics.jsonl" "$remote/metrics.jsonl"
    publish "$run/worker.log" "$remote/worker.log"
    gcloud storage cp --quiet --if-generation-match=0 "$run/complete.json" "$remote/complete.json"
}

run_arm() {
    local precision="$1" lag="$2" model="$3"
    local run="$work/runs/$precision/lag-$lag/seed-42"
    local remote="$prefix/$precision/lag-$lag/seed-42"
    mkdir -p "$run"
    if [[ -f "$run/complete.json" ]]; then
        publish_complete
        return
    fi
    python "$root/scripts/chess_grpo/metrics.py" resume "$run" "$lag"
    if [[ -f "$run/latest_checkpointed_iteration.txt" ]] && [[ "$(cat "$run/latest_checkpointed_iteration.txt")" == "$steps" ]]; then
        python "$root/scripts/chess_grpo/metrics.py" complete "$run" "$lag" "$steps"
        publish_complete
        return
    fi
    echo "GRPO_START precision=$precision lag=$lag seed=42"
    (
        while true; do
            publish "$run/metrics.jsonl" "$remote/metrics.jsonl" || true
            sleep 20
        done
    ) &
    local sync_pid=$!
    trap 'kill "$sync_pid" 2>/dev/null || true' EXIT

    python -m verl.trainer.main_ppo \
        "hydra.run.dir=$run/hydra" trainer.device=cuda +trainer.local_chess=True \
        trainer.n_gpus_per_node=1 trainer.nnodes=1 'trainer.logger=[console]' \
        "trainer.total_training_steps=$steps" trainer.total_epochs=2 \
        trainer.val_before_train=False trainer.test_freq=1 trainer.save_freq=16 \
        "trainer.default_local_dir=$run" "+trainer.chess_diagnostics_jsonl=$run/metrics.jsonl" \
        +actor_rollout_ref.actor.chess_diagnostics=True \
        "data.train_files=$work/data/rl-train.parquet" "data.val_files=$work/data/rl-eval.parquet" \
        "+data.benchmark_exclude_files=['$work/data/benchmark/*.parquet']" \
        data.train_batch_size=4 data.val_batch_size=20 data.max_prompt_length=288 data.max_response_length=128 \
        data.filter_overlong_prompts_workers=1 ++data.dataloader_num_workers=0 \
        +data.use_multiturn=True data.trust_remote_code=True +data.use_chat_template=False ++data.seed=42 \
        "actor_rollout_ref.model.path=$model" actor_rollout_ref.model.trust_remote_code=True \
        "++actor_rollout_ref.model.forward_precision=$precision" actor_rollout_ref.model.use_remove_padding=False \
        actor_rollout_ref.actor.ppo_mini_batch_size=4 actor_rollout_ref.actor.ppo_epochs=1 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 +actor_rollout_ref.actor.loss_micro_batch_size=8 \
        actor_rollout_ref.actor.use_torch_compile=False actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.optim.lr=1e-5 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.rollout.name=hf actor_rollout_ref.rollout.mode=sync \
        actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.val_kwargs.n=8 \
        actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
        actor_rollout_ref.rollout.val_kwargs.do_sample=True \
        actor_rollout_ref.rollout.max_model_len=1024 ++actor_rollout_ref.rollout.seed=42 \
        "++actor_rollout_ref.rollout.policy_lag=$lag" actor_rollout_ref.rollout.response_length=128 \
        actor_rollout_ref.rollout.interactive_mode.enable=True actor_rollout_ref.rollout.thinking_mode.enable=True \
        algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
        reward_model.reward_manager=batch "custom_reward_function.path=$root/rl/verl/reward_function_multiturn.py" \
        custom_reward_function.name=compute_score_batch 2>&1 | tee -a "$run/worker.log"
    kill "$sync_pid" 2>/dev/null || true
    wait "$sync_pid" 2>/dev/null || true
    trap - EXIT
    python "$root/scripts/chess_grpo/metrics.py" complete "$run" "$lag" "$steps"
    publish_complete
    find "$run" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' | while IFS= read -r checkpoint; do
        if [[ "${checkpoint##*/}" != "global_step_$steps" ]]; then rm -r -- "$checkpoint"; fi
    done
}

running=()
status=0
for precision in bf16 nvfp4; do
    [[ "$selection" == both || "$selection" == "$precision" ]] || continue
    mapfile -t configs < <(find "$work/models/$precision" -path '*/final/config.json' -print)
    if (( ${#configs[@]} != 1 )); then
        printf 'Expected one exported HF checkpoint for %s, found %s
' "$precision" "${#configs[@]}" >&2
        exit 1
    fi
    model="$(dirname -- "${configs[0]}")"
    for lag in 0 2 4 8 16 32; do
        if grep -Fxq "$prefix/$precision/lag-$lag/seed-42/complete.json" <<< "$archived"; then
            echo "GRPO_SKIP_COMPLETE precision=$precision lag=$lag seed=42"
            continue
        fi
        run_arm "$precision" "$lag" "$model" &
        running+=("$!")
        if (( ${#running[@]} == parallelism )); then
            wait "${running[0]}" || status=1
            running=("${running[@]:1}")
        fi
    done
done
for pid in "${running[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
