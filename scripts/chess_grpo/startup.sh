#!/usr/bin/env bash
set -euo pipefail

metadata() {
    curl --fail --silent --show-error --retry 3 -H 'Metadata-Flavor: Google' \
        "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"
}

run_dir=/var/lib/neon-chess-grpo
mkdir -p "$run_dir"
cd "$run_dir"
precision="$(metadata grpo-precision)"
prefix="$(metadata grpo-prefix)"
bundle="$(metadata grpo-bundle)"
case "$precision" in bf16|e4m3|nvfp4|both|all) ;; *) exit 2 ;; esac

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

for mode in bf16 e4m3 nvfp4; do
    if [[ "$precision" != all && "$precision" != "$mode" ]]; then
        [[ "$precision" == both && "$mode" != e4m3 ]] || continue
    fi
    if [[ ! -e "$mode.checkpoint-ready" ]]; then
        gcloud storage cp "${prefix%/*}/$mode/sft.tar" "$mode.sft.tar"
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
trap 'printf "quit\n" | nvidia-cuda-mps-control || true' EXIT
echo "GRPO_MPS_READY precision=$precision bundle=$bundle"
phase_dir="$run_dir/${prefix##*/}"
mkdir -p "$phase_dir"
for directory in data models venv; do
    ln -sfn "$run_dir/$directory" "$phase_dir/$directory"
done
bash repo/scripts/chess_grpo/sweep.sh "$precision" "$prefix" "$phase_dir"
