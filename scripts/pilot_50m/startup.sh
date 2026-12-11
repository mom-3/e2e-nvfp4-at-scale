#!/usr/bin/env bash
set -euo pipefail
export WORK=/var/lib/pilot-50m
mkdir -p "$WORK"
cd "$WORK"
exec >>"$WORK/startup.log" 2>&1
exec 9>"$WORK/worker.lock"
flock -n 9 || exit 0
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled WANDB_DISABLED=true OMP_NUM_THREADS=4
ROOT=gs://memorylayers/neon-chess-h100-50m/20261210/pilot-50m-clean
BASE=gs://memorylayers/neon-chess-h100-50m
NAME=$(curl -fsS --retry 5 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name)
case "$NAME" in
    pilot50m-sft) ;;
    pilot50m-w4a4-lag0) PRECISION=nvfp4 POLICY_LAG=0 ;;
    pilot50m-w4a16-lag0) PRECISION=nvfp4_w4a16 POLICY_LAG=0 ;;
    pilot50m-w4a4-lag64) PRECISION=nvfp4 POLICY_LAG=64 ;;
    pilot50m-bf16-lag0) PRECISION=bf16 POLICY_LAG=0 ;;
    *) exit 1 ;;
esac
# DLVM may install the Cloud SDK outside snap. Use its existing CLI at the locked path.
if [[ ! -x /snap/bin/gcloud ]]; then
    mkdir -p /snap/bin
    ln -s "$(command -v gcloud)" /snap/bin/gcloud
fi
storage() { /snap/bin/gcloud --project=memorylayers storage "$@"; }
exists() { storage objects describe "$1" --format='value(size)' >/dev/null; }
export RUN_DIR="$WORK/run" PYTHONPATH="$WORK/repo:$WORK/repo/rl"
mkdir -p repo data model run
REMOTE="$ROOT/$NAME"
SFT_URI="$ROOT/sft_50m_nvfp4_clean/sft_final.tar"
storage cp "$ROOT/code.tar.gz" code.tar.gz
tar -xzf code.tar.gz -C repo

for candidate in /opt/pytorch/bin/python /opt/pytorch-*/bin/python /opt/conda/bin/python /usr/bin/python3; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import torch' 2>/dev/null; then
        export PATH="$(dirname "$candidate"):$PATH"
        break
    fi
done
if ! command -v python >/dev/null; then
    mkdir -p "$WORK/bin"
    ln -sf "$(command -v python3)" "$WORK/bin/python"
    export PATH="$WORK/bin:$PATH"
fi
if [[ ! -e env.ready ]]; then
    # Triton builds its Python launcher on the first production forward pass.
    if ! python -c 'import pathlib, sysconfig; assert (pathlib.Path(sysconfig.get_path("include")) / "Python.h").is_file()'; then
        DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 -o DPkg::Lock::Timeout=120 install -y python3.10-dev
    fi
    # This image ships torchaudio 2.11 alongside torch 2.9. Chess needs no audio codec.
    python -m pip uninstall -y torchaudio
    # Keep the image's CUDA build of torch when resolving training dependencies.
    python -c 'import torch; print("torch==" + torch.__version__)' > torch-constraint.txt
    python -m pip install --no-cache-dir -c torch-constraint.txt --retries 5 --timeout 30 \
        transformers==4.51.3 'huggingface-hub>=0.30,<1' peft==0.15.2 datasets==3.6.0 \
        accelerate wandb pyarrow pandas python-chess==1.999 omegaconf==2.3.0 hydra-core==1.3.2 \
        tensordict==0.10.0 codetiming pylatexenc ray==2.52.1 torchdata==0.11.0
    touch env.ready
fi
if [[ ! -e data.ready ]]; then
    storage cp "$BASE/20261204/grpo-long-480-pavel62k/input/stage2-long-6532415-helper-pavel62k-v2.tgz" input.tgz
    tar -xzf input.tgz -C data ./data
    rm input.tgz
    touch data.ready
fi

benchmark() {
    python "$WORK/repo/scripts/chess_grpo/eval_full_benchmark.py" "$@" --batch-size 32 --seed 42 \
        --benchmark-dir "$WORK/data/data/benchmark" --output "$RUN_DIR/full_eval.json"
}
if [[ "$NAME" == pilot50m-sft ]]; then
    export MODEL_DIR="$WORK/model/final" POLICY_LAG=0
    if exists "$SFT_URI"; then
        storage cp "$SFT_URI" sft_final.tar
        tar -xf sft_final.tar -C model
    else
        mkdir -p parent corpus
        storage cp "$BASE/20261208/wsd-anneal/50m/50m_9.2B_latest/annealed.tar" parent.tar
        tar -xf parent.tar -C parent final
        storage cp "$BASE/20261204/shared-cot-long.tar" cot.tar
        tar -xf cot.tar -C corpus
        rm cot.tar
        python - <<'PY'
import os
from pathlib import Path
import yaml
work = Path(os.environ["WORK"])
repo = work / "repo"
base = repo / "sft/config/configs/qwen_multiturn_sft/sft_config_multi_path_2048.yaml"
cfg = yaml.safe_load(base.read_text())
cfg["model"].update(pretrained_model=str(work / "parent/final"), block_size=3072, rope_theta=1000000)
cfg["training"].update(epochs=3, forward_precision="nvfp4", backward_precision="bf16",
                       save_dir=str(work / "sft"), run_name="sft_50m_nvfp4_clean")
cfg["training"].pop("pretrained_weights", None)
cfg["training"]["optimizer"]["lr"] = 3e-4
cfg["data"].update(data_name="shared_cot_long", train_files=str(work / "corpus/cot"))
cfg["data"]["sft"]["cot_type"] = "trajectory_sep_no_labels"
assert cfg["training"]["batch_size"] * cfg["training"]["gradient_accumulation_steps"] == 64
assert cfg["data"]["sft"]["cot_field"] == "cot_by_method.trajectory_sep.cot_format_no_labels"
assert len(list((work / "corpus/cot").glob("shard-*.json"))) == 87
(work / "sft.yaml").write_text(yaml.safe_dump(cfg))
PY
        python repo/sft/scripts/train/run_sft.py --config "$WORK/sft.yaml" 2>&1 | tee "$RUN_DIR/train.log"
        mapfile -t configs < <(find "$WORK/sft" -path '*/final/config.json')
        [[ ${#configs[@]} == 1 ]]
        MODEL_DIR=$(dirname "${configs[0]}")
        python - "$MODEL_DIR" <<'PY'
import json, sys
from pathlib import Path
from llm_tokens.chess.rope import assert_rotary_config
from transformers import AutoModelForCausalLM
import torch
path = Path(sys.argv[1])
assert json.loads((path / "training_state.json").read_text())["epoch"] == 2
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
assert_rotary_config(model, 1000000)
PY
        tar -cf sft_final.tar -C "$(dirname "$MODEL_DIR")" final
        storage cp sft_final.tar "$SFT_URI"
    fi
    for PRECISION in nvfp4 nvfp4_w4a16 bf16; do
        export PRECISION
        target="$ROOT/sft_evals/$PRECISION/full_eval.json"
        if exists "$target"; then continue; fi
        if [[ "$PRECISION" == bf16 ]]; then
            bf_uri=$(python - <<'PY'
import json
from pathlib import Path
items = json.loads(Path("repo/results/sft_manifest_18.json").read_text())["checkpoints"]
print(next(item["gcs_uri"] for item in items if item["name"] == "50m_9.2B_bf16"))
PY
)
            mkdir -p baseline
            storage cp "$bf_uri" bf16.tar
            tar -xf bf16.tar -C baseline ./final
            MODEL_DIR="$WORK/baseline/final"
        fi
        bash repo/scripts/pilot_50m/stage2.sh --cfg job --resolve > "$RUN_DIR/config.yaml"
        benchmark --sft-export "$MODEL_DIR" --config "$RUN_DIR/config.yaml"
        storage cp "$RUN_DIR/full_eval.json" "$target"
    done
else
    export PRECISION POLICY_LAG MODEL_DIR="$WORK/model/final"
    storage cp "$SFT_URI" sft_final.tar
    tar -xf sft_final.tar -C model
    resume_uri="$ROOT/_spot_resume/$NAME.tar"
    checkpoint() { python repo/scripts/pilot_50m/spot_checkpoint.py "$1" "$RUN_DIR" "$resume_uri" "$POLICY_LAG"; }
    checkpoint restore
    (
        while sleep 30; do
            for file in metrics.jsonl train.log; do
                if [[ -s "$RUN_DIR/$file" ]]; then storage cp "$RUN_DIR/$file" "$REMOTE/$file" || true; fi
            done
            checkpoint save || echo "Retrying checkpoint publication on next sync"
        done
    ) &
    sync_pid=$!
    trap 'kill "$sync_pid" 2>/dev/null || true' EXIT
    recovered_step=$(cat "$RUN_DIR/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
    training_args=()
    if (( recovered_step > 0 )); then training_args+=(+trainer.initial_validation_already_complete=True); fi
    if (( recovered_step < 600 )); then
        bash repo/scripts/pilot_50m/stage2.sh "${training_args[@]}" 2>&1 | tee -a "$RUN_DIR/train.log"
    fi
    checkpoint save
    kill "$sync_pid" || true
    wait "$sync_pid" || true
    trap - EXIT
    config="$RUN_DIR/hydra/.hydra/config.yaml"
    storage cp "$config" "$REMOTE/config.yaml"
    storage cp "$RUN_DIR/metrics.jsonl" "$RUN_DIR/train.log" "$REMOTE/"
    benchmark --checkpoint "$RUN_DIR/global_step_600" --step 600 --config "$config"
    storage cp "$RUN_DIR/full_eval.json" "$REMOTE/full_eval.json"
    printf '{"run":"%s","precision":"%s","rollout_precision":"%s","lag":%d,"steps":600}\n' \
        "$NAME" "$PRECISION" "$PRECISION" "$POLICY_LAG" > "$RUN_DIR/complete.json"
    storage cp "$RUN_DIR/complete.json" "$REMOTE/complete.json"
fi
echo "Completed $NAME"
