#!/usr/bin/env bash
set -Eeuo pipefail
export WORK=/var/lib/tm50
mkdir -p "$WORK"
cd "$WORK"
exec 9>"$WORK/worker.lock"
flock -n 9 || exit 0
exec > >(tee -a "$WORK/startup.log" >/dev/ttyS0) 2>&1
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled WANDB_DISABLED=true OMP_NUM_THREADS=4
metadata() { curl -fsS --retry 4 --max-time 10 -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/$1"; }
storage() { gcloud --quiet --project=memorylayers storage "$@"; }
ARM=$(metadata attributes/tm-arm)
SLUG=$(metadata attributes/tm-slug)
CODE_COMMIT=$(metadata attributes/tm-revision)
CODE_SHA=$(metadata attributes/tm-bundle-sha256)
INSTANCE_ID=$(metadata id)
export ARM CODE_COMMIT INSTANCE_ID
[[ "$ARM" =~ ^(T0[1-4]|B0[1-3])$ && "$(metadata name)" == "tm50-${ARM,,}" ]]
[[ "$SLUG" =~ ^n4-[a-z0-9-]+$ && "$CODE_COMMIT" =~ ^[a-f0-9]{40}$ && "$CODE_SHA" =~ ^[a-f0-9]{64}$ && "$INSTANCE_ID" =~ ^[0-9]+$ ]]
BASE=gs://memorylayers/neon-chess-h100-50m
ROOT="$BASE/20261211/tm-50m-ablations"
REMOTE="$ROOT/$SLUG/_revisions/$CODE_COMMIT"
export RUN_DIR="$WORK/run" MODEL_DIR="$WORK/model/final" PRECISION=nvfp4 POLICY_LAG=0
export PYTHONPATH="$WORK/repo:$WORK/repo/rl"
mkdir -p repo data model "$RUN_DIR"
stage=bootstrap
heartbeat_pid=
backup_pid=
finish_shell() {
    local code=$?
    trap - EXIT
    if [[ -n "$heartbeat_pid" ]]; then kill "$heartbeat_pid" 2>/dev/null || true; fi
    if [[ -n "$backup_pid" ]]; then kill "$backup_pid" 2>/dev/null || true; fi
    if (( code != 0 )); then
        echo "TM50_EXIT arm=$ARM stage=$stage code=$code"
        if (( code == 143 || code == 130 )) || [[ "$(metadata preempted 2>/dev/null || true)" == TRUE ]]; then
            exit "$code"
        fi
        storage cp "$WORK/startup.log" "$REMOTE/startup.log" || true
        if [[ -s "$RUN_DIR/train.log" ]]; then storage cp "$RUN_DIR/train.log" "$REMOTE/train.log" || true; fi
        printf '{"arm":"%s","commit":"%s","instance_id":"%s","stage":"%s","exit":%d}\n' \
            "$ARM" "$CODE_COMMIT" "$INSTANCE_ID" "$stage" "$code" > "$WORK/failed.json"
        storage cp "$WORK/failed.json" "$REMOTE/failed.json" || true
    fi
    exit "$code"
}
trap finish_shell EXIT
for sdk in /snap/bin/gcloud /usr/bin/gcloud /opt/google-cloud-sdk/bin/gcloud; do
    if [[ -x "$sdk" ]]; then export PATH="$(dirname "$sdk"):$PATH"; break; fi
done
storage cp "$ROOT/_code/$CODE_COMMIT-$CODE_SHA.tar.gz" code.tar.gz
echo "$CODE_SHA  code.tar.gz" | sha256sum --check
tar -xzf code.tar.gz -C repo
TOOLS="$WORK/repo/scripts/tm50"
PILOT="$WORK/repo/scripts/pilot_50m/stage2.sh"
stage=environment
interpreter=
for candidate in /opt/pytorch/bin/python /opt/pytorch-*/bin/python /opt/conda/bin/python /usr/bin/python3; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import torch' 2>/dev/null; then
        interpreter=$candidate
        break
    fi
done
[[ -n "$interpreter" ]]
export PATH="$(dirname "$interpreter"):$PATH"
if [[ "${interpreter##*/}" != python ]]; then
    mkdir -p "$WORK/bin"
    # Preserve the selected virtualenv's interpreter path when the image calls it python3.
    printf '#!/bin/bash\nexec %q "$@"\n' "$interpreter" > "$WORK/bin/python"
    chmod +x "$WORK/bin/python"
    export PATH="$WORK/bin:$PATH"
fi
python -c 'import sys, torch; print("runtime", sys.executable, torch.__version__)'
[[ "$(python "$TOOLS/arms.py" "$ARM" slug)" == "$SLUG" ]]
if [[ ! -f "$WORK/env.ready" ]]; then
    if ! python -c 'import pathlib,sysconfig; assert (pathlib.Path(sysconfig.get_path("include"))/"Python.h").is_file()'; then
        DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 -o DPkg::Lock::Timeout=120 install -y python3.10-dev
    fi
    python -m pip uninstall -y torchaudio
    python -c 'import torch; print("torch=="+torch.__version__)' > torch-constraint.txt
    python -m pip install --no-cache-dir -c torch-constraint.txt --retries 5 --timeout 30 \
        transformers==4.51.3 'huggingface-hub>=0.30,<1' peft==0.15.2 datasets==3.6.0 \
        accelerate wandb pyarrow pandas python-chess==1.999 omegaconf==2.3.0 hydra-core==1.3.2 \
        tensordict==0.10.0 codetiming pylatexenc ray==2.52.1 torchdata==0.11.0
    touch "$WORK/env.ready"
fi

stage=inputs
storage cp "$BASE/20261204/grpo-long-480-pavel62k/input/stage2-long-6532415-helper-pavel62k-v2.tgz#1796669273174158" rl.tgz
storage cp "$BASE/20261210/pilot-50m-clean/sft_50m_nvfp4_clean/sft_final.tar#1796929829048962" sft.tar
echo 'e25db28051eaac0a1a8f1deba66780fe8e79260b69df54c1b4bd8cb70bac4e94  rl.tgz' | sha256sum --check
echo '2892f063b6fa630b1319aee63e2f2edf8b193b08326b0f1f3ca0db76c76ed11d  sft.tar' | sha256sum --check
tar -xzf rl.tgz -C data ./data
tar -xf sft.tar -C model

stage=assertions
python "$TOOLS/arms.py" "$ARM" overrides > "$WORK/overrides"
mapfile -t overrides < "$WORK/overrides"
overrides+=("++actor_rollout_ref.actor.chess_snapshot_dir=$RUN_DIR/forensics")
bash "$PILOT" "${overrides[@]}" --cfg job --resolve > "$RUN_DIR/config.yaml"
CUDA_VISIBLE_DEVICES='' python "$TOOLS/check_contract.py" --arm "$ARM" --config "$RUN_DIR/config.yaml" --sft "$MODEL_DIR"
python - <<'PY'
import json, os, subprocess
from pathlib import Path
from omegaconf import OmegaConf
import transformers
from llm_tokens.chess.rl_identity import checkpoint_identity, treatment_sha256

assert transformers.__version__ == "4.51.3"
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], text=True
).strip().splitlines()
assert len(gpu) == 1 and "A100" in gpu[0], gpu
run = Path(os.environ["RUN_DIR"])
identity = checkpoint_identity(OmegaConf.load(run / "config.yaml").actor_rollout_ref)
assert identity["arm"] == os.environ["ARM"]
receipt = dict(arm=identity["arm"], gpu=gpu[0], instance_id=os.environ["INSTANCE_ID"],
               commit=os.environ["CODE_COMMIT"], seed=42, treatment_identity=identity,
               treatment_sha256=treatment_sha256(identity), assertions="CPU contract, pinned clean SFT, A100 identity")
(run / "startup_ok.json").write_text(json.dumps(receipt) + "\n")
print("TM50_STARTUP_OK", json.dumps(receipt), flush=True)
PY
storage cp "$RUN_DIR/config.yaml" "$RUN_DIR/startup_ok.json" "$REMOTE/"

stage=restore
python -m scripts.tm50.worker restore
python -m scripts.tm50.worker heartbeat >>"$WORK/heartbeat.log" 2>&1 &
heartbeat_pid=$!
python -m scripts.tm50.worker backups >>"$WORK/checkpoints.log" 2>&1 &
backup_pid=$!
step=0
if [[ -s "$RUN_DIR/latest_checkpointed_iteration.txt" ]]; then step=$(cat "$RUN_DIR/latest_checkpointed_iteration.txt"); fi
if (( step < 600 )); then
    stage=training
    resume=()
    if (( step > 0 )); then resume+=(trainer.val_before_train=False); fi
    bash "$PILOT" "${overrides[@]}" "${resume[@]}" 2>&1 | tee -a "$RUN_DIR/train.log"
fi
stage=evaluation
python "$WORK/repo/scripts/chess_grpo/eval_full_benchmark.py" \
    --config "$RUN_DIR/config.yaml" --checkpoint "$RUN_DIR/global_step_600" --step 600 \
    --batch-size 32 --seed 42 --save-progress --per-puzzle --benchmark-dir "$WORK/data/data/benchmark" \
    --output "$RUN_DIR/full_eval.json" 2>&1 | tee -a "$RUN_DIR/train.log"
stage=publishing
kill -TERM "$heartbeat_pid" "$backup_pid"
wait "$heartbeat_pid"
wait "$backup_pid"
heartbeat_pid=
backup_pid=
python -m scripts.tm50.worker finish
echo "TM50_COMPLETE arm=$ARM instance_id=$INSTANCE_ID"
