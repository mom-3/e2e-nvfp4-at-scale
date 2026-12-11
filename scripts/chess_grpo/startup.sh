#!/usr/bin/env bash
set -euo pipefail

metadata() {
    curl --fail --silent --show-error --retry 3 -H 'Metadata-Flavor: Google' \
        "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"
}

run_dir=/var/lib/neon-chess-grpo
archive_name="$(metadata grpo-model-archive 2>/dev/null || true)"
if [[ "${archive_name:-sft.tar}" == sft-long.tar ]]; then
    run_dir=/var/lib/neon-chess-grpo-long
fi
mkdir -p "$run_dir"
cd "$run_dir"
if [[ "$archive_name" == sft-long.tar ]]; then
    exec >>startup.log 2>&1
fi
precision="$(metadata grpo-precision)"
prefix="$(metadata grpo-prefix)"
bundle="$(metadata grpo-bundle)"
prefix="$(metadata grpo-storage-prefix 2>/dev/null || printf '%s' "$prefix")"
bundle="$(metadata grpo-storage-bundle 2>/dev/null || printf '%s' "$bundle")"
case "$precision" in bf16|e4m3|nvfp4|both|all) ;; *) exit 2 ;; esac
model_prefix="$(metadata grpo-model-prefix 2>/dev/null || true)"
export GRPO_ROLLOUT_FORWARD_PRECISION="$(metadata grpo-rollout-precision 2>/dev/null || true)"
export GRPO_LAGS="$(metadata grpo-lags 2>/dev/null || true)"
export GRPO_MAX_CONCURRENT="$(metadata grpo-max-concurrent 2>/dev/null || true)"
export GRPO_EVAL_MAX_CONCURRENT="$(metadata grpo-eval-max-concurrent 2>/dev/null || true)"
export GRPO_EVAL_BATCH_SIZE="$(metadata grpo-eval-batch-size 2>/dev/null || true)"
export GRPO_ARTIFACT_PRECISION="$(metadata grpo-artifact-precision 2>/dev/null || true)"
export GRPO_EVAL_GATE="$(metadata grpo-eval-gate 2>/dev/null || true)"
node="$(metadata grpo-node 2>/dev/null || printf '%s' "$GRPO_ARTIFACT_PRECISION")"
export GRPO_MODEL_ARCHIVE="${archive_name:-sft.tar}"
if [[ "$archive_name" == sft-long.tar ]]; then
    export GRPO_STEPS=160 GRPO_TEST_FREQ=8 GRPO_SAVE_FREQ=32
    export GRPO_MAX_CONCURRENT=2 GRPO_EVAL_MAX_CONCURRENT=1 GRPO_EVAL_BATCH_SIZE=32
    export GRPO_MAX_RESPONSE_LENGTH=1024 GRPO_MAX_MODEL_LEN=2048
    export GRPO_TRAIN_BATCH_SIZE=16 GRPO_PPO_MINI_BATCH_SIZE=16
    export GRPO_PPO_MICRO_BATCH_SIZE=8 GRPO_LOG_PROB_MICRO_BATCH_SIZE=16
    export GRPO_EVAL_SFT_BASELINE=1
    if [[ "$GRPO_ARTIFACT_PRECISION" == rollout-nvfp4 || "$node" != "$GRPO_ARTIFACT_PRECISION" ]]; then
        unset GRPO_EVAL_SFT_BASELINE
    fi
fi

if [[ -x /opt/conda/bin/python ]]; then
    export PATH="/opt/conda/bin:$PATH"
fi
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 PYTHONUNBUFFERED=1
command -v gcloud
python_bin="$(command -v python || command -v python3)"
for candidate in /opt/pytorch/bin/python /opt/pytorch-*/bin/python /opt/conda/envs/*/bin/python; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import torch; assert torch.cuda.is_available()'; then
        python_bin="$candidate"
        break
    fi
done
"$python_bin" --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
status_object=
if [[ "$archive_name" == sft-long.tar ]]; then
    nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits \
        | awk 'NR == 1 && $1 >= 39000 && $1 < 43000 { valid = 1 } END { exit !(NR == 1 && valid) }'
    if [[ "$node" == "$GRPO_ARTIFACT_PRECISION" ]]; then
        status_object="$prefix/$GRPO_ARTIFACT_PRECISION/worker-status.json"
    else
        status_object="$prefix/$GRPO_ARTIFACT_PRECISION/worker-status-$node.json"
    fi
fi

record_status() {
    if [[ -n "$status_object" ]]; then
        printf '{"boot_id":"%s","status":"%s","exit_code":%s,"updated_at":"%s"}\n' \
            "$(cat /proc/sys/kernel/random/boot_id)" "$1" "$2" "$(date -u +%FT%TZ)" > worker-status.json
        gcloud storage cp --quiet worker-status.json "$status_object" || true
    fi
}

finish_startup() {
    local result=$?
    trap - EXIT
    record_status exited "$result"
    if [[ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]]; then
        printf 'quit\n' | nvidia-cuda-mps-control || true
    fi
    exit "$result"
}

trap finish_startup EXIT
record_status running 0

for mode in bf16 e4m3 nvfp4; do
    if [[ "$precision" != all && "$precision" != "$mode" ]]; then
        [[ "$precision" == both && "$mode" != e4m3 ]] || continue
    fi
    if [[ ! -e "$mode.checkpoint-ready" ]]; then
        gcloud storage cp "${model_prefix:-${prefix%/*}}/$mode/$GRPO_MODEL_ARCHIVE" "$mode.sft.tar"
        mkdir -p "models/$mode"
        tar -xf "$mode.sft.tar" -C "models/$mode"
        rm "$mode.sft.tar"
        touch "$mode.checkpoint-ready"
    fi
done

if [[ ! -e environment.ready ]]; then
    if ! "$python_bin" -m venv --system-site-packages venv; then
        apt-get update -o Acquire::Retries=3
        apt-get install -y python3-venv
        "$python_bin" -m venv --system-site-packages venv
    fi
    if ! venv/bin/python -c 'import torch; assert torch.cuda.is_available()'; then
        venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu129 'torch==2.9.0'
    fi
    venv/bin/python -m pip install --retries 5 --timeout 25 \
        'transformers==4.57.6' 'tokenizers==0.22.2' 'peft==0.18.0' \
        'numpy==2.2.6' 'pandas==2.3.3' 'pyarrow==22.0.0' 'python-chess==1.999' \
        'omegaconf==2.3.0' 'hydra-core==1.3.2' 'datasets==3.6.0' 'ray==2.52.1' \
        'tensordict==0.10.0' 'torchdata==0.11.0' codetiming psutil pylatexenc
    touch environment.ready
fi

if [[ ! -f source.bundle ]] || [[ "$(cat source.bundle)" != "$bundle" ]]; then
    until gcloud storage cp "$bundle" source.tgz; do sleep 20; done
    tar -xzf source.tgz
    printf '%s\n' "$bundle" > source.bundle.tmp
    mv source.bundle.tmp source.bundle
fi

export CUDA_MPS_PIPE_DIRECTORY="$run_dir/mps/pipe"
export CUDA_MPS_LOG_DIRECTORY="$run_dir/mps/log"
export TORCHINDUCTOR_CACHE_DIR="$run_dir/torchinductor-cache"
export TORCHINDUCTOR_COMPILE_THREADS=2
python_include="$(venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
if [[ ! -r "$python_include/Python.h" ]]; then
    NEEDRESTART_MODE=l apt-get install -y --no-install-recommends python3-dev
fi
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY" "$TORCHINDUCTOR_CACHE_DIR"
if ! printf 'get_server_list\n' | nvidia-cuda-mps-control >/dev/null 2>&1; then
    nvidia-cuda-mps-control -d
fi
echo "GRPO_MPS_READY precision=$precision bundle=$bundle"
phase_dir="$run_dir/${prefix##*/}"
mkdir -p "$phase_dir"
for directory in data models venv; do
    ln -sfn "$run_dir/$directory" "$phase_dir/$directory"
done
if [[ "$archive_name" == sft-long.tar && "$node" != "$GRPO_ARTIFACT_PRECISION" && "$precision" != bf16 ]]; then
    PYTHONPATH="$run_dir/repo" venv/bin/python - "$precision" <<'PY'
import sys
import torch
from llm_tokens.chess.projection_precision import quantize_eager
from llm_tokens.chess.triton_quant import quantize_activation_triton

mode = sys.argv[1]
torch.manual_seed(42)
with torch.no_grad():
    for shape in ((128, 512), (2, 128, 1024), (32, 1536), (4, 64, 2048)):
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        actual = quantize_activation_triton(x, mode)
        expected = quantize_eager(x, mode, weight=False)
        if not torch.equal(actual, expected):
            raise RuntimeError(f"Triton {mode} mismatch at {shape}")
print(f"GRPO_TRITON_BIT_EXACT mode={mode} max_diff=0.0", flush=True)
PY
fi
bash repo/scripts/chess_grpo/sweep.sh "$precision" "$prefix" "$phase_dir"
