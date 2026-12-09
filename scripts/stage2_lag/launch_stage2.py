#!/usr/bin/env python3
"""Launch all 16 Stage 2 Async Lag Spot A100 VMs in memorylayers/us-central1."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "scripts" / "stage2_lag" / "worker.sh"

ACCOUNT = "tpu-runner@memory-layers.iam.gserviceaccount.com"
PROJECT = "memorylayers"
ZONES = ["us-central1-b", "us-central1-c", "us-central1-a", "us-central1-f"]
GCS_PREFIX = "gs://memorylayers/neon-chess-h100-50m/20261209/stage2-async-lag"
CODE_URI = "gs://memorylayers/neon-chess-h100-50m/20261209/stage2-async-lag/code_v2.tar.gz"
DATA_URI = "gs://memorylayers/neon-chess-h100-50m/20261204/grpo-long-480-pavel62k/input/stage2-long-6532415-helper-pavel62k-v2.tgz"

SFT_50M_BF16 = "gs://memorylayers/neon-chess-h100-50m/20261208/sft/50m_9.2B_bf16/sft_final.tar"
SFT_50M_NVFP4 = "gs://memorylayers/neon-chess-h100-50m/20261208/sft/50m_9.2B_nvfp4/sft_final.tar"
SFT_20M_BF16 = "gs://memorylayers/neon-chess-h100-50m/20261208/sft/20m_11B_bf16/sft_final.tar"
SFT_20M_NVFP4 = "gs://memorylayers/neon-chess-h100-50m/20261208/sft/20m_11B_nvfp4/sft_final.tar"

RUNS = [
    # Group A: 50M@9.2B BF16 lag sweep (lag=0 in Stage 1)
    *[{"name": f"50m_bf16_lag{l}", "precision": "bf16", "rollout_precision": "null", "lag": l, "steps": 600, "sft_uri": SFT_50M_BF16} for l in (2, 4, 8, 16, 32, 64)],
    # Group B: 50M@9.2B E2E NVFP4 lag sweep (lag=0 in Stage 1)
    *[{"name": f"50m_nvfp4_lag{l}", "precision": "nvfp4", "rollout_precision": "null", "lag": l, "steps": 600, "sft_uri": SFT_50M_NVFP4} for l in (2, 4, 8, 16, 32, 64)],
    # Group C: Mismatch control (BF16-train + NVFP4-rollout)
    {"name": "50m_mismatch_lag0", "precision": "bf16", "rollout_precision": "nvfp4", "lag": 0, "steps": 600, "sft_uri": SFT_50M_BF16},
    {"name": "50m_mismatch_lag4", "precision": "bf16", "rollout_precision": "nvfp4", "lag": 4, "steps": 600, "sft_uri": SFT_50M_BF16},
    # Group D: 20M@11B scale verification at lag=16 (lag=0 in Stage 1)
    {"name": "20m_bf16_lag16", "precision": "bf16", "rollout_precision": "null", "lag": 16, "steps": 800, "sft_uri": SFT_20M_BF16},
    {"name": "20m_nvfp4_lag16", "precision": "nvfp4", "rollout_precision": "null", "lag": 16, "steps": 800, "sft_uri": SFT_20M_NVFP4},
]


def gcloud(*args):
    return ["/snap/bin/gcloud", f"--account={ACCOUNT}", *args]


def vm_name(run_name: str) -> str:
    return "s2lag-" + run_name.lower().replace("_", "-")


def create_vm(r: dict):
    name = vm_name(r["name"])
    meta = ",".join([
        f"rl-run-name={r['name']}",
        f"rl-precision={r['precision']}",
        f"rl-rollout-precision={r['rollout_precision']}",
        f"rl-policy-lag={r['lag']}",
        f"rl-sft-uri={r['sft_uri']}",
        f"rl-steps={r['steps']}",
        f"rl-gcs-prefix={GCS_PREFIX}",
        f"rl-code-uri={CODE_URI}",
        f"rl-data-uri={DATA_URI}",
    ])
    for zone in ZONES:
        res = subprocess.run(
            gcloud(
                "compute", "instances", "create", name,
                f"--project={PROJECT}", f"--zone={zone}",
                "--machine-type=a2-highgpu-1g",
                "--accelerator=type=nvidia-tesla-a100,count=1",
                "--provisioning-model=SPOT",
                "--instance-termination-action=STOP",
                "--maintenance-policy=TERMINATE",
                "--no-address",
                "--boot-disk-size=120GB",
                "--boot-disk-type=pd-balanced",
                "--scopes=https://www.googleapis.com/auth/devstorage.read_write",
                "--image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580",
                "--image-project=deeplearning-platform-release",
                f"--metadata={meta}",
                f"--metadata-from-file=startup-script={WORKER}",
                "--quiet",
            ),
            capture_output=True, text=True,
        )
        if res.returncode == 0:
            print(f"[OK] {name} ({r['name']}, lag={r['lag']}, {r['steps']} steps) -> {zone}", flush=True)
            return zone
        if "already exists" in res.stderr:
            print(f"[EXISTS] {name} already exists in {zone}", flush=True)
            return zone
        if "ZONE_RESOURCE_POOL_EXHAUSTED" in res.stderr or "STOCKOUT" in res.stderr:
            continue
        print(f"[ERR] {name} in {zone}: {res.stderr.strip()[:200]}", flush=True)
    print(f"[FAIL] Could not create {name} in any zone", flush=True)
    return None


def main():
    runs = RUNS
    if len(sys.argv) > 1:
        wanted = set(sys.argv[1:])
        runs = [r for r in RUNS if r["name"] in wanted]
    ok = 0
    for r in runs:
        if create_vm(r):
            ok += 1
    print(f"\nLaunched {ok}/{len(runs)} Stage 2 Async Lag VMs.", flush=True)


if __name__ == "__main__":
    main()
