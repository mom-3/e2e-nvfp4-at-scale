#!/usr/bin/env python3
"""Lightweight watchdog for Stage 2 Async Lag Spot A100 VMs (s2lag-*)."""

import json
import subprocess
import time
from datetime import datetime, timezone

ACCOUNT = "tpu-runner@memory-layers.iam.gserviceaccount.com"
PROJECT = "memorylayers"
GCS_PREFIX = "gs://memorylayers/neon-chess-h100-50m/20261209/stage2-async-lag"
INTERVAL_S = 180
TOTAL = 16


def gcloud(*args):
    return ["/snap/bin/gcloud", f"--account={ACCOUNT}", *args]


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
            f"--project={PROJECT}", "--filter=name~^s2lag-",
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
    print(f"[{ts()}] Stage 2 Watchdog started (interval={INTERVAL_S}s)", flush=True)
    while True:
        done = list_completed()
        vms = list_vms()
        running = sum(1 for v in vms if v["status"] == "RUNNING")
        terminated = [v for v in vms if v["status"] == "TERMINATED"]
        print(f"[{ts()}] s2 complete={len(done)}/{TOTAL} running={running} terminated={len(terminated)} total_vms={len(vms)}", flush=True)

        for v in vms:
            run = v["name"].removeprefix("s2lag-").replace("-", "_")
            if run in done:
                print(f"[{ts()}] DELETE completed VM {v['name']} ({v['zone']})", flush=True)
                subprocess.run(
                    gcloud("compute", "instances", "delete", v["name"], f"--project={PROJECT}", f"--zone={v['zone']}", "--quiet"),
                    capture_output=True, text=True,
                )

        for v in terminated:
            run = v["name"].removeprefix("s2lag-").replace("-", "_")
            if run in done:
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

        if len(done) >= TOTAL and len(list_vms()) == 0:
            print(f"[{ts()}] ALL {TOTAL}/{TOTAL} STAGE 2 COMPLETE AND ALL VMS DELETED. Exiting.", flush=True)
            break

        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    main()
