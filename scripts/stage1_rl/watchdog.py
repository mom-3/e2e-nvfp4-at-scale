#!/usr/bin/env python3
"""Lightweight watchdog for Stage 1 Sync RL Spot A100 VMs.

Every 180s:
- Deletes any s1rl-* VM whose complete.json is verified in GCS.
- Auto-restarts any TERMINATED s1rl-* VM that is not yet complete.
- Exits cleanly once 18/18 runs are complete and 0 s1rl-* VMs remain.
"""

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ACCOUNT = "tpu-runner@memory-layers.iam.gserviceaccount.com"
PROJECT = "memorylayers"
GCS_PREFIX = "gs://memorylayers/neon-chess-h100-50m/20261209/stage1-sync-rl"
MANIFEST = Path(__file__).resolve().parents[2] / "results" / "sft_manifest_18.json"
INTERVAL_S = 180


def gcloud(*args):
    return ["/snap/bin/gcloud", f"--account={ACCOUNT}", *args]


def vm_name(ckpt_name: str) -> str:
    return "s1rl-" + ckpt_name.lower().replace(".", "p").replace("_", "-")


def ts():
    return datetime.now(timezone.utc).strftime("%H:%M:%SZ")


def list_completed():
    res = subprocess.run(
        gcloud("storage", "ls", f"{GCS_PREFIX}/*/complete.json"),
        capture_output=True, text=True,
    )
    done = set()
    for line in res.stdout.splitlines():
        parts = line.strip().rstrip("/").split("/")
        if len(parts) >= 2 and parts[-1] == "complete.json":
            done.add(parts[-2])
    return done


def list_vms():
    res = subprocess.run(
        gcloud(
            "compute", "instances", "list",
            f"--project={PROJECT}", "--filter=name~^s1rl-",
            "--format=json(name,zone,status)",
        ),
        capture_output=True, text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return []
    vms = json.loads(res.stdout)
    for v in vms:
        v["zone"] = v["zone"].rsplit("/", 1)[-1]
    return vms


def main():
    manifest = json.loads(MANIFEST.read_text())
    vm_to_run = {vm_name(c["name"]): c["name"] for c in manifest["checkpoints"]}
    total = len(vm_to_run)
    print(f"[{ts()}] Watchdog started for {total} Stage 1 Sync RL VMs (interval={INTERVAL_S}s)", flush=True)

    while True:
        done = list_completed()
        vms = list_vms()
        running = sum(1 for v in vms if v["status"] == "RUNNING")
        terminated = [v for v in vms if v["status"] == "TERMINATED"]
        print(f"[{ts()}] complete={len(done)}/{total} running={running} terminated={len(terminated)} total_vms={len(vms)}", flush=True)

        # 1. Delete any VM whose run is already complete in GCS
        for v in vms:
            run = vm_to_run.get(v["name"])
            if run and run in done:
                print(f"[{ts()}] DELETE completed VM {v['name']} ({v['zone']})", flush=True)
                subprocess.run(
                    gcloud("compute", "instances", "delete", v["name"], f"--project={PROJECT}", f"--zone={v['zone']}", "--quiet"),
                    capture_output=True, text=True,
                )

        # 2. Restart any TERMINATED VM that is not yet complete
        for v in terminated:
            run = vm_to_run.get(v["name"])
            if run and run in done:
                continue
            print(f"[{ts()}] RESTART preempted VM {v['name']} ({v['zone']})", flush=True)
            res = subprocess.run(
                gcloud("compute", "instances", "start", v["name"], f"--project={PROJECT}", f"--zone={v['zone']}", "--quiet"),
                capture_output=True, text=True,
            )
            if res.returncode == 0:
                print(f"[{ts()}] RESTART OK: {v['name']}", flush=True)
            else:
                err = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "unknown error"
                print(f"[{ts()}] RESTART DEFERRED: {v['name']} ({err[:160]})", flush=True)

        if len(done) >= total and len(list_vms()) == 0:
            print(f"[{ts()}] ALL {total}/{total} COMPLETE AND ALL VMS DELETED. Exiting.", flush=True)
            break

        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    main()
