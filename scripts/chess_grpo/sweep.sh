#!/usr/bin/env bash
set -euo pipefail

selection="${1:?precision}"
prefix="${2:?GCS results prefix}"
work="${3:?working directory}"
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
export PATH="$work/venv/bin:$PATH" PYTHONPATH="$root:$root/rl" PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
steps="${GRPO_STEPS:-160}"
test_freq="${GRPO_TEST_FREQ:-8}"
save_freq="${GRPO_SAVE_FREQ:-32}"

publish() {
    local file="$1" destination="$2"
    [[ ! -s "$file" ]] || gcloud storage cp --quiet "$file" "$destination"
}

parallelism="${GRPO_MAX_CONCURRENT:-3}"
[[ "$parallelism" =~ ^[1-6]$ ]] || { echo "Expected 1 to 6 concurrent arms" >&2; exit 2; }
eval_parallelism="${GRPO_EVAL_MAX_CONCURRENT:-$parallelism}"
[[ "$eval_parallelism" =~ ^[1-6]$ ]] || { echo "Expected 1 to 6 concurrent evaluations" >&2; exit 2; }
eval_batch_size="${GRPO_EVAL_BATCH_SIZE:-128}"
[[ "$eval_batch_size" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive evaluation batch size" >&2; exit 2; }
rollout_precision="${GRPO_ROLLOUT_FORWARD_PRECISION:-null}"
max_response_length="${GRPO_MAX_RESPONSE_LENGTH:-128}"
max_model_len="${GRPO_MAX_MODEL_LEN:-1024}"
train_batch_size="${GRPO_TRAIN_BATCH_SIZE:-4}"
ppo_mini_batch_size="${GRPO_PPO_MINI_BATCH_SIZE:-4}"
ppo_micro_batch_size="${GRPO_PPO_MICRO_BATCH_SIZE:-32}"
log_prob_micro_batch_size="${GRPO_LOG_PROB_MICRO_BATCH_SIZE:-32}"
artifact_precision="${GRPO_ARTIFACT_PRECISION:-}"

refresh_archive() {
    if ! archived="$(gcloud storage ls --recursive "$prefix/" 2>&1)"; then
        if [[ "$archived" != *"One or more URLs matched no objects"* ]]; then
            printf '%s\n' "$archived" >&2
            return 1
        fi
        archived=""
    fi
}

refresh_archive
for interval in "$steps" "$test_freq" "$save_freq" "$max_response_length" "$max_model_len" \
    "$train_batch_size" "$ppo_mini_batch_size" "$ppo_micro_batch_size" "$log_prob_micro_batch_size"; do
    [[ "$interval" =~ ^[1-9][0-9]*$ ]] || { echo "GRPO intervals must be positive integers" >&2; exit 2; }
done

is_archived() {
    grep -Fxq "$1" <<< "$archived"
}

evaluate_arm() {
    local precision="$1" lag="$2"
    local run="$work/runs/$precision/lag-$lag/seed-42"
    local remote="$prefix/${artifact_precision:-$precision}/lag-$lag/seed-42"
    if is_archived "$remote/full_eval.json"; then
        echo "GRPO_SKIP_FULL_EVAL precision=$precision lag=$lag seed=42"
        return
    fi
    echo "GRPO_EVAL_START precision=$precision lag=$lag seed=42"
    if [[ ! -s "$run/full_eval.json" ]]; then
        if [[ ! -s "$run/global_step_$steps/actor/learner.pt" ]]; then
            printf 'Final learner checkpoint missing for %s lag %s\n' "$precision" "$lag" >&2
            return 1
        fi
        python "$root/scripts/chess_grpo/eval_full_benchmark.py" \
            --checkpoint "$run/global_step_$steps" --step "$steps" --batch-size "$eval_batch_size" \
            --config "$run/hydra/.hydra/config.yaml" --benchmark-dir "$work/data/benchmark" \
            --output "$run/full_eval.json" 2>&1 | tee -a "$run/full_eval.log"
    fi
    gcloud storage cp --quiet --if-generation-match=0 "$run/full_eval.json" "$remote/full_eval.json"
}

publish_complete() {
    publish "$run/metrics.jsonl" "$remote/metrics.jsonl"
    publish "$run/worker.log" "$remote/worker.log"
    if [[ "${GRPO_MODEL_ARCHIVE:-}" == sft-long.tar ]]; then
        publish "$run/hydra/.hydra/config.yaml" "$remote/config.yaml"
    fi
    gcloud storage cp --quiet --if-generation-match=0 "$run/complete.json" "$remote/complete.json"
}

run_arm() {
    local precision="$1" lag="$2" model="$3"
    local run="$work/runs/$precision/lag-$lag/seed-42"
    local remote="$prefix/${artifact_precision:-$precision}/lag-$lag/seed-42"
    mkdir -p "$run"
    if is_archived "$remote/complete.json"; then
        echo "GRPO_SKIP_COMPLETE precision=$precision lag=$lag seed=42"
        return
    fi
    if [[ -f "$run/complete.json" ]]; then
        publish_complete
        return
    fi
    python "$root/scripts/chess_grpo/metrics.py" resume "$run" "$lag" "$steps" --test-freq "$test_freq" --require-k3
    if [[ -f "$run/latest_checkpointed_iteration.txt" ]] && [[ "$(cat "$run/latest_checkpointed_iteration.txt")" == "$steps" ]]; then
        python "$root/scripts/chess_grpo/metrics.py" complete "$run" "$lag" "$steps" --test-freq "$test_freq" --require-k3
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
        "trainer.total_training_steps=$steps" trainer.total_epochs=100 \
        trainer.val_before_train=False "trainer.test_freq=$test_freq" "trainer.save_freq=$save_freq" trainer.max_actor_ckpt_to_keep=2 \
        "trainer.default_local_dir=$run" "+trainer.chess_diagnostics_jsonl=$run/metrics.jsonl" \
        +actor_rollout_ref.actor.chess_diagnostics=True \
        "data.train_files=$work/data/rl-train.parquet" "data.val_files=$work/data/rl-eval.parquet" \
        "+data.benchmark_exclude_files=['$work/data/benchmark/*.parquet']" \
        "data.train_batch_size=$train_batch_size" data.val_batch_size=20 data.max_prompt_length=288 "data.max_response_length=$max_response_length" \
        data.filter_overlong_prompts_workers=1 ++data.dataloader_num_workers=0 \
        +data.use_multiturn=True data.trust_remote_code=True +data.use_chat_template=False ++data.seed=42 \
        "actor_rollout_ref.model.path=$model" actor_rollout_ref.model.trust_remote_code=True \
        "++actor_rollout_ref.model.forward_precision=$precision" actor_rollout_ref.model.use_remove_padding=False \
        "actor_rollout_ref.rollout.forward_precision=$rollout_precision" \
        "actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size" actor_rollout_ref.actor.ppo_epochs=1 \
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size" +actor_rollout_ref.actor.loss_micro_batch_size=8 \
        actor_rollout_ref.actor.use_torch_compile=False actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.optim.lr=1e-5 \
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size" \
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size" \
        actor_rollout_ref.rollout.name=hf actor_rollout_ref.rollout.mode=sync \
        actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.val_kwargs.n=8 \
        actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
        actor_rollout_ref.rollout.val_kwargs.do_sample=True \
        "actor_rollout_ref.rollout.max_model_len=$max_model_len" ++actor_rollout_ref.rollout.seed=42 \
        "++actor_rollout_ref.rollout.policy_lag=$lag" "actor_rollout_ref.rollout.response_length=$max_response_length" \
        actor_rollout_ref.rollout.interactive_mode.enable=True actor_rollout_ref.rollout.thinking_mode.enable=True \
        algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
        reward_model.reward_manager=batch "custom_reward_function.path=$root/rl/verl/reward_function_multiturn.py" \
        custom_reward_function.name=compute_score_batch 2>&1 | tee -a "$run/worker.log"
    kill "$sync_pid" 2>/dev/null || true
    wait "$sync_pid" 2>/dev/null || true
    trap - EXIT
    python "$root/scripts/chess_grpo/metrics.py" complete "$run" "$lag" "$steps" --test-freq "$test_freq" --require-k3
    publish_complete
    find "$run" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' | while IFS= read -r checkpoint; do
        if [[ "${checkpoint##*/}" != "global_step_$steps" ]]; then rm -r -- "$checkpoint"; fi
    done
}

status=0
running=()
reap_arm() {
    local finished="" pid
    local remaining=()
    if ! wait -n -p finished "${running[@]}"; then
        if [[ -n "${finished:-}" ]]; then
            status=1
        else
            # Bash may have collected a fast exit before wait -n subscribed.
            finished="${running[0]}"
            wait "$finished" || status=1
        fi
    fi
    for pid in "${running[@]}"; do
        [[ "$pid" == "$finished" ]] || remaining+=("$pid")
    done
    running=("${remaining[@]}")
}

launch_arm() {
    "$@" &
    running+=("$!")
    if (( ${#running[@]} >= parallelism )); then
        reap_arm
    fi
}

wait_for_arms() {
    while (( ${#running[@]} > 0 )); do
        reap_arm
    done
    return "$status"
}

precisions=()
read -r -a lags <<< "${GRPO_LAGS:-0 2 4 8 16 32 64}"
for lag in "${lags[@]}"; do
    [[ "$lag" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Invalid lag: $lag" >&2; exit 2; }
done
for precision in bf16 e4m3 nvfp4; do
    if [[ "$selection" != all && "$selection" != "$precision" ]]; then
        [[ "$selection" == both && "$precision" != e4m3 ]] || continue
    fi
    precisions+=("$precision")
done
(( ${#precisions[@]} )) || { echo "Unknown precision selection: $selection" >&2; exit 2; }

echo "GRPO_PHASE training precision=$selection"
for precision in "${precisions[@]}"; do
    mapfile -t configs < <(find "$work/models/$precision" -path '*/final/config.json' -print)
    if (( ${#configs[@]} != 1 )); then
        printf 'Expected one exported HF checkpoint for %s, found %s
' "$precision" "${#configs[@]}" >&2
        exit 1
    fi
    model="$(dirname -- "${configs[0]}")"
    for lag in "${lags[@]}"; do
        if is_archived "$prefix/${artifact_precision:-$precision}/lag-$lag/seed-42/complete.json"; then
            echo "GRPO_SKIP_COMPLETE precision=$precision lag=$lag seed=42"
            continue
        fi
        launch_arm run_arm "$precision" "$lag" "$model"
    done
done
wait_for_arms

refresh_archive
for precision in "${precisions[@]}"; do
    for lag in "${lags[@]}"; do
        if ! is_archived "$prefix/${artifact_precision:-$precision}/lag-$lag/seed-42/complete.json"; then
            printf 'Training completion marker missing for %s lag %s\n' "$precision" "$lag" >&2
            exit 1
        fi
    done
done

if [[ -n "${GRPO_EVAL_GATE:-}" ]]; then
    echo "GRPO_WAIT_GROUP_TRAINING precision=${artifact_precision:-$selection}"
    until gcloud storage objects describe "$prefix/$GRPO_EVAL_GATE" >/dev/null 2>&1; do
        sleep 30
    done
    refresh_archive
fi

echo "GRPO_PHASE full_eval precision=$selection"
parallelism="$eval_parallelism"
for precision in "${precisions[@]}"; do
    for lag in "${lags[@]}"; do
        launch_arm evaluate_arm "$precision" "$lag"
    done
done
wait_for_arms

if [[ "${GRPO_EVAL_SFT_BASELINE:-}" == 1 ]]; then
    refresh_archive
    for precision in "${precisions[@]}"; do
        remote="$prefix/sft-baseline/$precision/full_eval.json"
        if is_archived "$remote"; then
            continue
        fi
        config="$work/runs/$precision/lag-${lags[0]}/seed-42/hydra/.hydra/config.yaml"
        model="$(dirname -- "$(find "$work/models/$precision" -path '*/final/config.json' -print)")"
        output="$work/sft-baseline/$precision/full_eval.json"
        echo "GRPO_SFT_BASELINE_START precision=$precision seed=42"
        if [[ ! -s "$output" ]]; then
            python "$root/scripts/chess_grpo/eval_full_benchmark.py" \
                --sft-export "$model" --step 0 --batch-size "$eval_batch_size" \
                --config "$config" --benchmark-dir "$work/data/benchmark" --output "$output"
        fi
        gcloud storage cp --quiet --if-generation-match=0 "$output" "$remote"
    done
fi
