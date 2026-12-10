"""Publish a committed bundle, place the 11 approved spot jobs, and reconcile them through cleanup.

Run under a durable local service: python3 launch.py watch --commit <tested-local-commit>.
Use the status subcommand for a read-only per-instance GPU/startup/learner report.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from arms import ARMS, ROOT, vm_name

PROJECT = "memorylayers"
ACCOUNT = "tpu-runner@memory-layers.iam.gserviceaccount.com"
LABEL = "ablation-50m-m1m2-20261210"
ZONES = tuple(f"us-central1-{suffix}" for suffix in "abc")
IMAGE = "pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261208"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PATHS = ("llm_tokens", "rl", "scripts/pilot_50m/stage2.sh", "scripts/chess_grpo/eval_full_benchmark.py",
         "scripts/ablation_50m_m1m2")


def gc(*args, check=True):
    result = subprocess.run(["/snap/bin/gcloud", f"--account={ACCOUNT}", f"--project={PROJECT}",
                             "--quiet", *map(str, args)], capture_output=True, text=True)
    if check and result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result


def missing(message):
    return any(t in message.lower() for t in ("not found", "404", "no urls matched", "matched no objects"))


def artifact(arm, key):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "result.json"
        result = gc("storage", "cp", f"{ROOT}/{arm}/{key}", path, check=False)
        if result.returncode:
            if missing(result.stderr):
                return None
            raise RuntimeError(result.stderr.strip())
        return json.loads(path.read_text())


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args])


def bundle(commit, directory):
    path = directory / "code.tar.gz"
    git("archive", "--format=tar.gz", f"--output={path}", commit, "--", *PATHS)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    uri = f"{ROOT}/_code/{commit}-{checksum}.tar.gz"
    result = gc("storage", "cp", "--if-generation-match=0", path, uri, check=False)
    if result.returncode:
        # Immutable object already exists when a controller is restarted.
        if not any(t in result.stderr.lower() for t in ("conditionnotmet", "precondition", "412")):
            raise RuntimeError(result.stderr.strip())
        fetched = directory / "existing.tar.gz"
        gc("storage", "cp", uri, fetched)
        if hashlib.sha256(fetched.read_bytes()).hexdigest() != checksum:
            raise RuntimeError("Published code hash differs")
    startup = directory / "startup.sh"
    startup.write_bytes(git("show", f"{commit}:scripts/ablation_50m_m1m2/startup.sh"))
    return startup, checksum


def fleet(commit):
    expr = " OR ".join(f"name={vm_name(arm)}" for arm in ARMS)
    rows = json.loads(gc("compute", "instances", "list", f"--filter={expr}",
                         "--format=json(name,id,zone,status,labels)").stdout)
    result = {}
    names = {vm_name(arm): arm for arm in ARMS}
    for row in rows:
        name = row["name"]
        zone = row["zone"].split("/")[-1]
        labels = row.get("labels", {})
        if (name not in names or name in result or zone not in ZONES or labels.get("experiment") != LABEL
                or labels.get("revision") != commit or labels.get("arm") != names[name].lower()):
            raise RuntimeError(f"Unexpected instance identity {row}")
        result[name] = dict(zone=zone, id=str(row["id"]), status=row["status"])
    return result


def create(arm, commit, startup, checksum, iteration):
    name = vm_name(arm)
    offset = (int(arm[1:]) - 3 + iteration) % len(ZONES)
    for zone in ZONES[offset:] + ZONES[:offset]:
        result = gc("compute", "instances", "create", name, f"--zone={zone}", "--machine-type=a2-highgpu-1g",
                    "--accelerator=type=nvidia-tesla-a100,count=1", "--provisioning-model=SPOT",
                    "--instance-termination-action=DELETE", "--maintenance-policy=TERMINATE", "--no-address",
                    "--scopes=https://www.googleapis.com/auth/devstorage.read_write",
                    "--boot-disk-size=200GB", "--boot-disk-type=pd-balanced", "--boot-disk-auto-delete",
                    f"--image={IMAGE}", "--image-project=deeplearning-platform-release",
                    f"--labels=experiment={LABEL},revision={commit},arm={arm.lower()}",
                    f"--metadata=ablation-arm={arm},ablation-commit={commit},ablation-code-sha256={checksum}",
                    f"--metadata-from-file=startup-script={startup}", check=False)
        if result.returncode == 0:
            print(f"{arm} {name} created in {zone}", flush=True)
            return
        msg = result.stderr.lower()
        if "already exists" in msg:
            return  # Validate identity in the next regional inventory.
        if not any(s in msg for s in ("resource_pool_exhausted", "stockout", "does not have enough resources",
                                      "currently unavailable", "not available", "unsupported", "not supported",
                                      "quota", "insufficient")):
            raise RuntimeError(f"{arm} create in {zone}: {result.stderr.strip()}")
        print(f"{arm} placement unavailable in {zone}: {result.stderr.strip()}", flush=True)


def delete_worker(arm, vm, commit):
    # Revalidate the exact instance ID and both ownership labels immediately before cleanup.
    name = vm_name(arm)
    result = gc("compute", "instances", "describe", name, f"--zone={vm['zone']}",
                "--format=json(id,labels)", check=False)
    if result.returncode and missing(result.stderr):
        return
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    current = json.loads(result.stdout)
    labels = current.get("labels", {})
    if (str(current["id"]), labels.get("experiment"), labels.get("revision"), labels.get("arm")) != (
            vm["id"], LABEL, commit, arm.lower()):
        raise RuntimeError(f"Refusing stale instance identity {name}")
    gc("compute", "instances", "delete", name, f"--zone={vm['zone']}")
    print(f"{arm} released {name} ({vm['id']})", flush=True)


def reconcile(arm, commit, machines, startup, checksum, iteration):
    vm = machines.get(vm_name(arm))
    done = artifact(arm, "complete.json")
    if done:
        files = done.get("artifacts", {})
        if ((done.get("arm"), done.get("commit"), done.get("steps"), done.get("seed")) != (arm, commit, 600, 42)
                or done.get("condition") != ARMS[arm] or not str(done.get("instance_id", "")).isdigit()
                or set(files) != {"full_eval.json", "metrics.jsonl", "train.log", "config.yaml"}
                or not all(v["bytes"] > 0 and len(v["sha256"]) == 64 for v in files.values())):
            raise ValueError(f"Invalid completion receipt for {arm}")
        if vm:
            if str(done["instance_id"]) != vm["id"]:
                raise ValueError(f"Completion for {arm} belongs to another VM lifetime")
            delete_worker(arm, vm, commit)
        return "complete"
    failed = artifact(arm, "failed.json")
    if failed and (failed.get("commit"), failed.get("arm")) == (commit, arm):
        if vm is None or (failed.get("instance_id") == vm["id"] and vm["status"] == "RUNNING"):
            if vm:
                delete_worker(arm, vm, commit)
            print(f"{arm} failed in {failed.get('stage')}, diagnostics retained at {ROOT}/{arm}/", flush=True)
            return "failed"
    if vm is None:
        create(arm, commit, startup, checksum, iteration)
    elif vm["status"] == "TERMINATED":
        delete_worker(arm, vm, commit)  # Next reconciliation recreates from the latest published checkpoint.
    return "pending"


def status(arm, commit, machines):
    vm = machines.get(vm_name(arm))
    if not vm:
        complete = artifact(arm, "complete.json")
        failed = None if complete else artifact(arm, "failed.json")
        return dict(arm=arm, vm=None, receipt=complete or failed)
    health = artifact(arm, "status.json")
    if health and (health["instance_id"], health["commit"]) != (vm["id"], commit):
        health = None
    startup = artifact(arm, "startup_ok.json")
    ok = bool(startup and (startup["instance_id"], startup["commit"]) == (vm["id"], commit))
    return dict(arm=arm, vm=vm, startup_ok=ok, health=health)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("watch", "status"))
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    commit = git("rev-parse", "--verify", f"{args.commit}^{{commit}}").decode().strip()
    if args.action == "status":
        machines = fleet(commit)
        with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
            rows = list(pool.map(lambda arm: status(arm, commit, machines), ARMS))
        print(json.dumps(rows, indent=2))
        return
    state_dir = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / LABEL
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir / "controller.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        startup, checksum = bundle(commit, Path(tmp))
        pending = set(ARMS)
        failed = set()
        iteration = 0
        with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
            while pending:
                try:
                    machines = fleet(commit)
                except RuntimeError as error:
                    print(f"Inventory retry: {error}", flush=True)
                    time.sleep(30)
                    continue
                futures = {arm: pool.submit(reconcile, arm, commit, machines, startup, checksum, iteration)
                           for arm in sorted(pending)}
                for arm, future in futures.items():
                    try:
                        result = future.result()
                    except Exception as error:
                        print(f"{arm} reconciliation retry: {error}", flush=True)
                        continue
                    if result in ("failed", "complete"):
                        pending.remove(arm)
                    if result == "failed":
                        failed.add(arm)
                iteration += 1
                if pending:
                    time.sleep(45)
        if failed:
            raise SystemExit("Failed arms: " + ", ".join(sorted(failed)))


if __name__ == "__main__":
    main()
