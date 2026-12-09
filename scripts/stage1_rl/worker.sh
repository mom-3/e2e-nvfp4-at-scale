#!/usr/bin/env bash
set -euo pipefail

metadata() {
    curl --fail --silent --show-error --retry 3 -H 'Metadata-Flavor: Google' \
        "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"
}

WORK=/var/lib/stage1-rl
mkdir -p "$WORK"
cd "$WORK"
exec >>"$WORK/startup.log" 2>&1

RUN_NAME="$(metadata rl-run-name)"
PRECISION="$(metadata rl-precision)"
SFT_URI="$(metadata rl-sft-uri)"
STEPS="$(metadata rl-steps)"
GCS_PREFIX="$(metadata rl-gcs-prefix)"
CODE_URI="$(metadata rl-code-uri)"
DATA_URI="$(metadata rl-data-uri)"

REMOTE="$GCS_PREFIX/$RUN_NAME"
echo "[$(date -u +%FT%TZ)] START run=$RUN_NAME precision=$PRECISION steps=$STEPS remote=$REMOTE"

if gcloud storage ls "$REMOTE/complete.json" >/dev/null 2>&1; then
    echo "Already complete in GCS, exiting."
    exit 0
fi

export CLOUDSDK_CORE_DISABLE_PROMPTS=1 PYTHONUNBUFFERED=1
export WANDB_MODE=disabled WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# 1. Bootstrap Python env (idempotent across Spot restarts)
if [[ ! -e "$WORK/env.ready" ]]; then
    sudo apt-get update -qq && sudo apt-get install -y -qq python3.10-dev >/dev/null 2>&1 || true
    python3 -m pip uninstall -y torchaudio >/dev/null 2>&1 || true
    python3 -m pip install -q --retries 5 --timeout 30 \
        "transformers==4.51.3" "huggingface-hub>=0.30.0,<1.0" "peft==0.15.2" \
        "datasets==3.6.0" "pandas" "pyarrow" "python-chess==1.999" \
        "omegaconf==2.3.0" "hydra-core==1.3.2" "tensordict==0.10.0" \
        "codetiming" "pylatexenc" "ray==2.52.1" "torchdata==0.11.0"
    touch "$WORK/env.ready"
fi

# 2. Stage code, data, and SFT model
if [[ ! -e "$WORK/code.ready" ]]; then
    rm -rf "$WORK/repo" && mkdir -p "$WORK/repo"
    gcloud storage cp --quiet "$CODE_URI" "$WORK/code.tar.gz"
    tar -xzf "$WORK/code.tar.gz" -C "$WORK/repo"
    rm -f "$WORK/code.tar.gz"
    touch "$WORK/code.ready"
fi

if [[ ! -e "$WORK/data.ready" ]]; then
    mkdir -p "$WORK/data"
    gcloud storage cp --quiet "$DATA_URI" "$WORK/input.tgz"
    tar -xzf "$WORK/input.tgz" -C "$WORK/data"
    rm -f "$WORK/input.tgz"
    touch "$WORK/data.ready"
fi

if [[ ! -e "$WORK/model.ready" ]]; then
    mkdir -p "$WORK/model"
    gcloud storage cp --quiet "$SFT_URI" "$WORK/sft_final.tar"
    tar -xf "$WORK/sft_final.tar" -C "$WORK/model"
    rm -f "$WORK/sft_final.tar"
    touch "$WORK/model.ready"
fi

MODEL_DIR="$(dirname -- "$(find "$WORK/model" -path '*/final/config.json' -print | head -n 1)")"
RUN_DIR="$WORK/run"
mkdir -p "$RUN_DIR"

export PYTHONPATH="$WORK/repo:$WORK/repo/rl"

# Background metrics/log sync every 30s
(
    while true; do
        [[ -s "$RUN_DIR/metrics.jsonl" ]] && gcloud storage cp --quiet "$RUN_DIR/metrics.jsonl" "$REMOTE/metrics.jsonl" || true
        [[ -s "$RUN_DIR/train.log" ]] && gcloud storage cp --quiet "$RUN_DIR/train.log" "$REMOTE/train.log" || true
        sleep 30
    done
) &
SYNC_PID=$!
trap 'kill "$SYNC_PID" 2>/dev/null || true' EXIT

# 3. Run Stage 1 Sync GRPO (bs=16, G=8, Zero-TIM eager, B3-B4 eval every 50 steps)
python3 -m verl.trainer.main_ppo \
    "hydra.run.dir=$RUN_DIR/hydra" trainer.device=cuda +trainer.local_chess=True \
    trainer.n_gpus_per_node=1 trainer.nnodes=1 'trainer.logger=[console]' \
    "trainer.total_training_steps=$STEPS" trainer.total_epochs=100 \
    trainer.val_before_train=True trainer.test_freq=50 trainer.save_freq=50 trainer.max_actor_ckpt_to_keep=2 \
    "trainer.default_local_dir=$RUN_DIR" "+trainer.chess_diagnostics_jsonl=$RUN_DIR/metrics.jsonl" \
    +actor_rollout_ref.actor.chess_diagnostics=True \
    "data.train_files=$WORK/data/data/rl-train.parquet" \
    "data.val_files=['$WORK/data/data/benchmark/test_B3.parquet','$WORK/data/data/benchmark/test_B4-checked.parquet']" \
    "+data.benchmark_exclude_files=['$WORK/data/data/benchmark/*.parquet']" \
    data.train_batch_size=16 data.val_batch_size=64 data.max_prompt_length=512 data.max_response_length=1024 \
    data.filter_overlong_prompts=True data.filter_overlong_prompts_workers=8 ++data.dataloader_num_workers=0 \
    +data.use_multiturn=True data.trust_remote_code=True +data.use_chat_template=False ++data.seed=42 \
    "actor_rollout_ref.model.path=$MODEL_DIR" actor_rollout_ref.model.trust_remote_code=True \
    "++actor_rollout_ref.model.forward_precision=$PRECISION" actor_rollout_ref.model.use_remove_padding=False \
    +actor_rollout_ref.rollout.forward_precision=null \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 +actor_rollout_ref.actor.loss_micro_batch_size=16 \
    actor_rollout_ref.actor.use_torch_compile=False actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.name=hf actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.max_model_len=2048 ++actor_rollout_ref.rollout.seed=42 \
    ++actor_rollout_ref.rollout.policy_lag=0 actor_rollout_ref.rollout.response_length=1024 \
    ++actor_rollout_ref.rollout.use_static_cache=False \
    ++actor_rollout_ref.rollout.compile_decode=False \
    ++actor_rollout_ref.rollout.compact_interval=0 \
    actor_rollout_ref.rollout.interactive_mode.enable=True actor_rollout_ref.rollout.thinking_mode.enable=True \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
    reward_model.reward_manager=batch "custom_reward_function.path=$WORK/repo/rl/verl/reward_function_multiturn.py" \
    custom_reward_function.name=compute_score_batch 2>&1 | tee -a "$RUN_DIR/train.log"

# 4. Full B1-B5 eval (1,484 puzzles, n=8) at final checkpoint
if [[ -s "$RUN_DIR/global_step_$STEPS/actor/learner.pt" ]]; then
    python3 "$WORK/repo/scripts/chess_grpo/eval_full_benchmark.py" \
        --checkpoint "$RUN_DIR/global_step_$STEPS" --step "$STEPS" --batch-size 64 \
        --config "$RUN_DIR/hydra/.hydra/config.yaml" --benchmark-dir "$WORK/data/data/benchmark" \
        --output "$RUN_DIR/full_eval.json" 2>&1 | tee -a "$RUN_DIR/full_eval.log"
    gcloud storage cp --quiet "$RUN_DIR/full_eval.json" "$REMOTE/full_eval.json"
fi

# 5. Final upload
gcloud storage cp --quiet "$RUN_DIR/metrics.jsonl" "$REMOTE/metrics.jsonl"
gcloud storage cp --quiet "$RUN_DIR/train.log" "$REMOTE/train.log"
gcloud storage cp --quiet "$RUN_DIR/hydra/.hydra/config.yaml" "$REMOTE/config.yaml"
printf '{"run":"%s","precision":"%s","steps":%s,"completed_at":"%s"}\n' \
    "$RUN_NAME" "$PRECISION" "$STEPS" "$(date -u +%FT%TZ)" > "$RUN_DIR/complete.json"
gcloud storage cp --quiet "$RUN_DIR/complete.json" "$REMOTE/complete.json"
echo "[$(date -u +%FT%TZ)] COMPLETE run=$RUN_NAME"
