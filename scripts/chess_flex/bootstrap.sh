#!/usr/bin/env bash
set -euo pipefail
# Run as a Compute Engine startup script. The controller supplies three Bash arguments.
mode="${1:?precision}"
bundle="${2:?GCS bundle}"
uri="${3:?result prefix}"
sum="${4:?bundle SHA256}"
work=/var/lib/neon-chess
mkdir -p "$work"
exec > >(tee -a "$work/worker.log") 2>&1
cd "$work"
trap 'status=$?; trap - EXIT; set +e; if command -v gcloud >/dev/null; then printf "%s\n" "$status" > exit.status; gcloud storage cp --quiet worker.log "$uri/$mode/worker.log"; gcloud storage cp --quiet exit.status "$uri/$mode/exit.status"; fi; shutdown -h now' EXIT

account="$(curl -fsS --retry 3 -H 'Metadata-Flavor: Google' \
    http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/email)"
[[ "$account" == tpu-runner@memory-layers.iam.gserviceaccount.com ]] || exit 90
export CLOUDSDK_CORE_ACCOUNT="$account"

if ! command -v gcloud >/dev/null; then
    curl -fsSL --retry 3 https://packages.cloud.google.com/apt/doc/apt-key.gpg |
        gpg --batch --yes --dearmor -o /usr/share/keyrings/neon-google-cloud.gpg
    echo 'deb [signed-by=/usr/share/keyrings/neon-google-cloud.gpg] https://packages.cloud.google.com/apt cloud-sdk main' >/etc/apt/sources.list.d/neon-cloud-sdk.list
    apt-get -q update
    apt-get -qy install google-cloud-cli
fi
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
bash repo/scripts/chess_flex/worker.sh "$mode" "$work/data" "$work/artifacts"
