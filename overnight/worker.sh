#!/usr/bin/env bash
set -euo pipefail

bundle_uri="$1"
bundle_sha="$2"
stage="$3"
mode="$4"
lag="$5"
steps="$6"
run_uri="$7"
parent_stage="$8"

work="$HOME/.cache/neon-chess/$bundle_sha"
mkdir -p "$work"
exec 9>"$work/worker.lock"
flock -n 9 || exit 75
cd "$work"

if [[ ! -f bundle.ok ]]; then
    gcloud storage cp --quiet "$bundle_uri" bundle.tar.gz
    sha256sum --check <<<"$bundle_sha  bundle.tar.gz"
    tar -xzf bundle.tar.gz
    rm bundle.tar.gz
    touch bundle.ok
fi

if [[ ! -f python.ok ]]; then
    if [[ ! -x "$work/bin/uv" ]]; then
        mkdir -p "$work/bin"
        curl -fsSL --retry 3 https://github.com/astral-sh/uv/releases/download/0.9.26/uv-x86_64-unknown-linux-gnu.tar.gz |
            tar -xz --strip-components=1 -C "$work/bin" uv-x86_64-unknown-linux-gnu/uv
    fi
    "$work/bin/uv" venv --python 3.12.12 "$work/venv"
    "$work/bin/uv" pip install --python "$work/venv/bin/python" \
        --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.0+cpu'
    "$work/bin/uv" pip install --python "$work/venv/bin/python" \
        'torch_xla[tpu]==2.9.0' 'transformers==4.57.6' 'numpy==2.3.5' \
        'pandas==2.3.3' 'pyarrow==22.0.0' 'python-chess==1.999' 'tokenizers==0.22.2'
    touch python.ok
fi

python_lib="$("$work/venv/bin/python" -c 'import sys; print(sys.base_prefix + "/lib")')"
export LD_LIBRARY_PATH="$python_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PJRT_DEVICE=TPU
unset XLA_USE_BF16 XLA_DOWNCAST_BF16
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OVERNIGHT_CODE_SHA256="$bundle_sha"
export XLA_PERSISTENT_CACHE_PATH="$work/xla-cache"
mkdir -p "$XLA_PERSISTENT_CACHE_PATH"

if [[ ! -f tpu.ok ]]; then
    "$work/venv/bin/python" -m overnight.smoke --backend xla --data "$work/data"
    touch tpu.ok
    echo "TPU_READY"
fi

local_path="$work/runs/$mode/$stage"
remote_path="$run_uri/$mode/$stage"
if [[ "$stage" == rl ]]; then
    local_path="$local_path/lag-$lag"
    remote_path="$remote_path/lag-$lag"
fi
args=(--backend xla --data "$work/data" --local "$local_path" --remote "$remote_path")
if [[ -n "$parent_stage" ]]; then
    args+=(--parent-local "$work/runs/$mode/$parent_stage" --parent-remote "$run_uri/$mode/$parent_stage")
fi
exec "$work/venv/bin/python" -m overnight.train "$stage" --mode "$mode" --lag "$lag" --steps "$steps" "${args[@]}"
