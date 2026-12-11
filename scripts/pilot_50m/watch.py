"""Place one production pilot worker, replace a preempted worker and delete it after upload."""

import argparse
import fcntl
import json
import subprocess
import time
from pathlib import Path

PROJECT = "memorylayers"
ACCOUNT = "tpu-runner@memory-layers.iam.gserviceaccount.com"
ROOT = "gs://memorylayers/neon-chess-h100-50m/20261210/pilot-50m-clean"
LABEL = "pilot-50m-clean-20261210"
ZONES = tuple(f"us-central1-{z}" for z in "abc")
SFT = "pilot50m-sft"
NAMES = (SFT, "pilot50m-w4a4-lag0", "pilot50m-w4a16-lag0", "pilot50m-w4a4-lag64", "pilot50m-bf16-lag0")


def gcloud(*args, check=True):
    return subprocess.run(["/snap/bin/gcloud", f"--account={ACCOUNT}", f"--project={PROJECT}",
                           "--quiet", *args], check=check, text=True, capture_output=True)


def present(uri):
    result = gcloud("storage", "objects", "describe", uri, "--format=value(size)", check=False)
    if result.returncode == 0:
        return int(result.stdout.strip()) > 0
    if any(s in result.stderr for s in ("404", "not found", "No URLs matched", "matched no objects")):
        return False
    raise RuntimeError(result.stderr)


def complete(name):
    if name == SFT:
        keys = [f"sft_evals/{mode}/full_eval.json" for mode in ("bf16", "nvfp4", "nvfp4_w4a16")]
        keys.append("sft_50m_nvfp4_clean/sft_final.tar")
    else:
        keys = [f"{name}/{key}" for key in ("complete.json", "full_eval.json", "metrics.jsonl", "config.yaml", "train.log")]
    return all(present(f"{ROOT}/{key}") for key in keys)


def current(name):
    rows = json.loads(gcloud("compute", "instances", "list", f"--filter=name={name}",
                             "--format=json(name,id,zone,status,labels)").stdout)
    if len(rows) > 1:
        raise ValueError(f"Ambiguous pilot VM name {name}")
    if not rows:
        return None
    row = rows[0]
    zone = row["zone"].split("/")[-1]
    if row["name"] != name or zone not in ZONES or row.get("labels", {}).get("experiment") != LABEL:
        raise ValueError(f"Unexpected VM identity for {name}: {row}")
    return zone, row["id"]


def create(name):
    startup = Path(__file__).with_name("startup.sh").resolve()
    for zone in ZONES:
        result = gcloud(
            "compute", "instances", "create", name, f"--zone={zone}", "--machine-type=a2-highgpu-1g",
            "--accelerator=type=nvidia-tesla-a100,count=1", "--provisioning-model=SPOT",
            "--instance-termination-action=DELETE", "--maintenance-policy=TERMINATE", "--no-address",
            "--scopes=https://www.googleapis.com/auth/devstorage.read_write", "--boot-disk-size=100GB",
            "--image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580",
            "--image-project=deeplearning-platform-release", f"--labels=experiment={LABEL}",
            f"--metadata-from-file=startup-script={startup}", check=False,
        )
        if result.returncode == 0:
            print(f"Created {name} in {zone}", flush=True)
            return
        print(result.stderr.strip(), flush=True)
        if "already exists" in result.stderr:
            return
        if not any(word in result.stderr.lower() for word in
                   ("resource_pool_exhausted", "stockout", "does not have enough resources",
                    "currently unavailable", "not available", "unsupported", "not supported")):
            raise RuntimeError(f"Create failed for {name} in {zone}")


def watch(name):
    # One controller per name even across local shell restarts.
    with Path(f"/tmp/{LABEL}-{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            vm = current(name)
            if complete(name):
                if vm:
                    gcloud("compute", "instances", "delete", name, f"--zone={vm[0]}")
                    print(f"Deleted {name} ({vm[1]}) after all uploads", flush=True)
                return
            if not vm:
                create(name)
            time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    watch(parser.parse_args().name)
