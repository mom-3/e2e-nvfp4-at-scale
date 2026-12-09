#!/usr/bin/env python3
"""Launch all 18 Stage 1 Sync GRPO runs on Spot A100s in memorylayers/us-central1."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results" / "sft_manifest_18.json"
WORKER = ROOT / "scripts" / "stage1_rl" / "worker.sh"

ACCOUNT = "tpu-runner@memory-layers.iam.gserviceaccount.com"
PROJECT = "memorylayers"
ZONES = ["us-central1-c", "us-central1-b", "us-central1-a", "us-central1-f"]
GCS_PREFIX = "gs://memorylayers/neon-chess-h100-50m/20261209/stage1-sync-rl"
DATA_URI = "gs://memorylayers/neon-chess-h100-50m/20261204/grpo-long-480-pavel62k/input/stage2-long-6532415-helper-pavel62k-v2.tgz"
CODE_URI = f"{GCS_PREFIX}/code.tar.gz"

STEPS_BY_SIZE = {"10m": 1000, "20m": 800, "50m": 600}


def gcloud(*args):
    return ["/snap/bin/gcloud", f"--account={ACCOUNT}", *args]


def upload_code():
    tar_path = Path("/tmp/stage1_rl_code.tar.gz")
    subprocess.run(
        ["git", "-C", str(ROOT), "archive", "--format=tar.gz", "-o", str(tar_path), "HEAD"],
        check=True,
    )
    subprocess.run(gcloud("storage", "cp", "--quiet", str(tar_path), CODE_URI), check=True)
    print(f"Uploaded code tarball to {CODE_URI}", flush=True)


def vm_name(ckpt_name: str) -> str:
    return "s1rl-" + ckpt_name.lower().replace(".", "p").replace("_", "-")


def create_vm(ckpt: dict):
    name = vm_name(ckpt["name"])
    steps = STEPS_BY_SIZE[ckpt["size"]]
    meta = ",".join([
        f"rl-run-name={ckpt['name']}",
        f"rl-precision={ckpt['precision']}",
        f"rl-sft-uri={ckpt['gcs_uri']}",
        f"rl-steps={steps}",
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
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            print(f"[OK] {name} ({ckpt['name']}, {steps} steps) -> {zone}", flush=True)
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
    upload_code()
    manifest = json.loads(MANIFEST.read_text())
    ckpts = manifest["checkpoints"]
    if len(sys.argv) > 1:
        wanted = set(sys.argv[1:])
        ckpts = [c for c in ckpts if c["name"] in wanted or c["size"] in wanted]
    ok = 0
    for ckpt in ckpts:
        if create_vm(ckpt):
            ok += 1
    print(f"\nLaunched {ok}/{len(ckpts)} Stage 1 Sync RL VMs.", flush=True)


if __name__ == "__main__":
    main()
