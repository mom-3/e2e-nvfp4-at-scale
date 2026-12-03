#!/usr/bin/env bash
set -euo pipefail
# Run as a Compute Engine startup script. The controller supplies three Bash arguments.
mode="${1:?precision}"
bundle="${2:?GCS bundle}"
uri="${3:?result prefix}"
sum="${4:?bundle SHA256}"
work=/var/lib/neon-chess
mkdir -p "$work"
exec 8>"$work/bootstrap.lock"
flock -n 8 || exit 0
exec > >(tee "$work/worker.log" 8>&-) 2>&1
cd "$work"
log_publisher=
finish() {
    local status=$?
    trap - EXIT
    set +e
    if [[ -n "$log_publisher" ]]; then
        kill "$log_publisher"
        wait "$log_publisher"
    fi
    if command -v gcloud >/dev/null; then
        printf '%s\n' "$status" > exit.status
        gcloud storage cp --quiet worker.log "$uri/$mode/worker.log"
        gcloud storage cp --quiet exit.status "$uri/$mode/exit.status"
    fi
    if (( status == 0 )); then
        # A guest poweroff can put these VMs into automatic repair.
        # Request a Compute Engine stop after publishing the final results.
        instance="$(metadata instance/name)"
        zone="$(metadata instance/zone)"
        project="$(metadata project/project-id)"
        gcloud compute instances stop "${instance:?}" --zone="${zone##*/}" \
            --project="${project:?}" --async --quiet
    fi
    exit "$status"
}
trap finish EXIT

metadata() {
    curl -fsS --retry 3 -H 'Metadata-Flavor: Google' \
        "http://metadata.google.internal/computeMetadata/v1/$1"
}

account="$(metadata instance/service-accounts/default/email)"
[[ "$account" == tpu-runner@memory-layers.iam.gserviceaccount.com ]] || exit 90
export CLOUDSDK_CORE_ACCOUNT="$account"

if ! command -v gcloud >/dev/null; then
    curl -fsSL --retry 3 https://packages.cloud.google.com/apt/doc/apt-key.gpg |
        gpg --batch --yes --dearmor -o /usr/share/keyrings/neon-google-cloud.gpg
    echo 'deb [signed-by=/usr/share/keyrings/neon-google-cloud.gpg] https://packages.cloud.google.com/apt cloud-sdk main' >/etc/apt/sources.list.d/neon-cloud-sdk.list
    apt-get -q update
    apt-get -qy install google-cloud-cli
fi
previous_exit="$uri/$mode/exit.status"
if gcloud storage ls "$previous_exit" >/dev/null 2>&1; then
    gcloud storage mv --quiet "$previous_exit" "$uri/$mode/exit-$(date -u +'%Y%m%dT%H%M%SZ').status"
fi
(
    while true; do
        if cp worker.log worker.snapshot.log; then
            gcloud storage cp --quiet worker.snapshot.log "$uri/$mode/worker.log" || true
        fi
        sleep 15
    done
) </dev/null >/dev/null 2>&1 8>&- &
log_publisher=$!
printf 'NEON_BOOT %s %s\n' "$mode" "$(date -u +'%FT%TZ')"
gcloud storage cp --quiet "$bundle" bundle.tar.gz
sha256sum --check <<<"$sum  bundle.tar.gz"
tar -xzf bundle.tar.gz
curl -fsSL --retry 3 https://github.com/astral-sh/uv/releases/download/0.9.26/uv-x86_64-unknown-linux-gnu.tar.gz |
    tar -xz --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
./uv venv --python 3.12.12 venv
./uv pip install --python venv/bin/python --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.0+cpu'
./uv pip install --python venv/bin/python \
    'torch_xla[tpu]==2.9.0' 'transformers==4.57.6' 'tokenizers==0.22.2' 'peft==0.18.0' \
    'accelerate==1.12.0' 'numpy==2.3.5' 'pandas==2.3.3' 'pyarrow==22.0.0' 'python-chess==1.999' \
    'omegaconf==2.3.0' 'hydra-core==1.3.2' 'datasets==3.6.0' 'ray==2.52.1' \
    'tensordict==0.10.0' 'torchdata==0.11.0' codetiming psutil wandb pylatexenc
export PATH="$work/venv/bin:$PATH"
export NEON_RESULTS_GCS="$uri/$mode"
# Compute Engine ct6e-standard-4t VMs have four local chips but no Cloud TPU
# API tpu-env metadata. Use host bounds so PJRT can derive per-process bounds.
export TPU_SKIP_MDS_QUERY=1 TPU_ACCELERATOR_TYPE=v6e-4 TPU_WORKER_ID=0 TPU_WORKER_HOSTNAMES=localhost
export TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=2,2,1
bash repo/scripts/chess_flex/worker.sh "$mode" "$work/data" "$work/artifacts"
