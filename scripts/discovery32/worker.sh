#!/bin/bash
set -euo pipefail
export WORK=/var/lib/discovery32
mkdir -p "$WORK"
cd "$WORK"
exec >>startup.log 2>&1
exec 9>worker.lock
flock -n 9 || exit 0
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled WANDB_DISABLED=true OMP_NUM_THREADS=4
BASE=gs://memorylayers/neon-chess-h100-50m
ROOT=$BASE/20261210/pilot-50m-clean
OUT=$BASE/20261211/discovery32-v1
storage() { gcloud --project=memorylayers storage "$@"; }
id=$(curl -fsS --retry 5 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/id)
trap 'rc=$?; tail -100 startup.log > tail.txt; storage cp tail.txt "$OUT/$id.exit-$rc"' EXIT
(while sleep 60; do tail -50 startup.log > progress.txt; storage cp progress.txt "$OUT/$id.log" || true; done) 9>&- &
export RUN_DIR="$WORK/run" PYTHONPATH="$WORK/repo:$WORK/repo/rl"
mkdir -p repo data model run
storage cp "$OUT/input.tar.gz" input.tar.gz
tar -xzf input.tar.gz
storage cp "$ROOT/code.tar.gz" code.tar.gz
python3 -c 'import tarfile; assert tarfile.open("code.tar.gz").pax_headers["comment"].startswith("8ce53df")'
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
storage cp "$ROOT/sft_50m_nvfp4_clean/sft_final.tar" sft.tar
tar -xf sft.tar -C model
for arm in ARMS_TO_RUN; do
    echo "BEGIN $arm"
    export PRECISION=nvfp4 POLICY_LAG=0 MODEL_DIR="$WORK/model/final"
    if [[ $arm != sft ]]; then
        case "$arm" in
            lag0) run=pilot50m-w4a4-lag0 ;;
            lag64) run=pilot50m-w4a4-lag64; POLICY_LAG=64 ;;
            bf16) run=pilot50m-bf16-lag0; PRECISION=bf16 ;;
        esac
        storage cp "$ROOT/_spot_resume/$run.tar" ckpt.tar
        tar xf ckpt.tar global_step_600/actor/learner.pt latest_checkpointed_iteration.txt
        test "$(cat latest_checkpointed_iteration.txt)" = 600
        rm ckpt.tar
    fi
    bash repo/scripts/pilot_50m/stage2.sh --cfg job --resolve > run/config.yaml
    storage ls "$OUT/$arm/*.json.gz" 2>/dev/null | sed 's|.*/||' > skip || true
    python sample.py "$arm" "$OUT/$arm"
done
