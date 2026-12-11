"""Place, monitor and release only the four clean TM50 spot workers."""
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

if __package__:
    from .arms import ARMS, ROOT, lag, vm_name
else:
    from arms import ARMS, ROOT, lag, vm_name

REPO = Path(__file__).resolve().parents[2]
PROJECT = "memorylayers"
ACCOUNT = "tpu-runner@memory-layers.iam.gserviceaccount.com"
LABEL = "tm50-ablations-20261211"
ZONES = tuple(f"us-central1-{suffix}" for suffix in "abc")
IMAGE = "pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261208"
STARTUP = "scripts/tm50/startup.sh"
SOURCE_PATHS = ("llm_tokens", "rl", "scripts/pilot_50m/stage2.sh", "scripts/chess_grpo/eval_full_benchmark.py",
                "scripts/ablation_50m_m1m2", "scripts/tm50")


def gcloud(*args, check=True):
    result = subprocess.run(["/snap/bin/gcloud", f"--account={ACCOUNT}", f"--project={PROJECT}",
                             "--quiet", *map(str, args)], text=True, capture_output=True)
    if check and result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result


def missing(message):
    text = message.lower()
    if any(word in text for word in ("401", "403", "forbidden", "denied")):
        return False
    return any(word in text for word in ("matched no objects", "no urls matched", "not found", "404"))


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args])


def publish(commit, work):
    archive = work / "code.tar.gz"
    git("archive", "--format=tar.gz", f"--output={archive}", commit, "--", *SOURCE_PATHS)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    uri = f"{ROOT}/_code/{commit}-{digest}.tar.gz"
    result = gcloud("storage", "cp", "--if-generation-match=0", archive, uri, check=False)
    if result.returncode:
        if not any(s in result.stderr.lower() for s in ("412", "precondition", "conditionnotmet")):
            raise RuntimeError(result.stderr.strip())
        # On controller restart verify that an earlier publication really contained these bytes.
        existing = work / "existing.tar.gz"
        gcloud("storage", "cp", uri, existing)
        if hashlib.sha256(existing.read_bytes()).hexdigest() != digest:
            raise ValueError("Existing code bundle checksum mismatch")
    startup = work / "startup.sh"
    startup.write_bytes(git("show", f"{commit}:{STARTUP}"))
    return startup, digest


def labels(arm, commit):
    return dict(experiment=LABEL, revision=commit, arm=arm.lower())


def owned(arm, row, commit):
    zone = row["zone"].split("/")[-1]
    if (row["name"] != vm_name(arm) or zone not in ZONES or not str(row["id"]).isdigit()
            or not labels(arm, commit).items() <= row.get("labels", {}).items()):
        raise ValueError(f"Unexpected instance identity: {row}")
    return dict(id=str(row["id"]), name=row["name"], zone=zone, status=row["status"])


def fleet(commit, selected=ARMS):
    names = {vm_name(arm): arm for arm in selected}
    filters = " OR ".join(f"name={name}" for name in names)
    rows = json.loads(gcloud("compute", "instances", "list", f"--filter={filters}",
                             "--format=json(name,id,zone,status,labels)").stdout)
    machines = {}
    for row in rows:
        arm = names.get(row["name"])
        if arm is None or arm in machines:
            raise ValueError(f"Unexpected or repeated name: {row['name']}")
        machines[arm] = owned(arm, row, commit)
    return machines


def create(arm, commit, startup, digest, cycle):
    name = vm_name(arm)
    offset = (int(arm[1:]) - 1 + cycle) % len(ZONES)
    for zone in ZONES[offset:] + ZONES[:offset]:
        metadata = f"tm-arm={arm},tm-slug={ARMS[arm]},tm-revision={commit},tm-bundle-sha256={digest}"
        tags = ",".join(f"{k}={v}" for k, v in labels(arm, commit).items())
        result = gcloud("compute", "instances", "create", name, f"--zone={zone}",
                        "--machine-type=a2-highgpu-1g", "--accelerator=type=nvidia-tesla-a100,count=1",
                        "--provisioning-model=SPOT", "--instance-termination-action=DELETE",
                        "--maintenance-policy=TERMINATE", "--no-address",
                        "--scopes=https://www.googleapis.com/auth/devstorage.read_write", "--boot-disk-size=200GB",
                        "--boot-disk-type=pd-balanced", "--boot-disk-auto-delete", f"--image={IMAGE}",
                        "--image-project=deeplearning-platform-release", f"--labels={tags}", f"--metadata={metadata}",
                        f"--metadata-from-file=startup-script={startup}", check=False)
        if result.returncode == 0:
            print(f"{name} created in {zone}", flush=True)
            return
        msg = result.stderr.lower()
        if "already exists" in msg:
            return
        print(f"{name} placement in {zone}: {result.stderr.strip()}", flush=True)
        if not any(reason in msg for reason in ("resource_pool_exhausted", "stockout", "not available",
                    "currently unavailable", "does not have enough resources", "not supported",
                    "unsupported", "quota", "insufficient", "was not found")):
            # Unknown API outcome: inventory again before considering a second zone.
            raise RuntimeError(result.stderr.strip())


def release(arm, vm, commit):
    name = vm_name(arm)
    if vm["zone"] not in ZONES or vm["name"] != name:
        raise ValueError("Invalid cleanup target")
    result = gcloud("compute", "instances", "describe", name, f"--zone={vm['zone']}",
                    "--format=json(name,id,zone,status,labels)", check=False)
    if result.returncode:
        if missing(result.stderr):
            return
        raise RuntimeError(result.stderr.strip())
    current = owned(arm, json.loads(result.stdout), commit)
    if current["id"] != vm["id"] or current["zone"] != vm["zone"]:
        raise ValueError(f"Refusing to delete replaced instance {name}")
    gcloud("compute", "instances", "delete", name, f"--zone={vm['zone']}")
    print(f"released {name} {vm['id']}", flush=True)


def artifact(arm, commit, name):
    uri = f"{ROOT}/{ARMS[arm]}/_revisions/{commit}/{name}"
    result = gcloud("storage", "cat", uri, check=False)
    if result.returncode == 0:
        return json.loads(result.stdout)
    if missing(result.stderr):
        return None
    raise RuntimeError(result.stderr.strip())


def verify_completion(arm, commit, receipt):
    run = f"{ROOT}/{ARMS[arm]}/_revisions/{commit}"
    if (receipt.get("arm"), receipt.get("condition"), receipt.get("commit"), receipt.get("steps"),
            receipt.get("seed")) != (arm, ARMS[arm], commit, 600, 42):
        raise ValueError(f"{arm} completion identity mismatch")
    expected = {"full_eval.json", "metrics.jsonl", "train.log", "config.yaml"}
    if set(receipt.get("artifacts", {})) != expected:
        raise ValueError(f"{arm} missing terminal evidence")
    with tempfile.TemporaryDirectory() as tmp:
        gcloud("storage", "cp", *[f"{run}/{key}" for key in sorted(expected)], tmp)
        for key in expected:
            data = (Path(tmp) / key).read_bytes()
            if receipt["artifacts"][key] != {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}:
                raise ValueError(f"{arm} terminal object integrity failure: {key}")
        report = json.loads((Path(tmp) / "full_eval.json").read_bytes())
    identity = receipt["treatment_identity"]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    if (digest != receipt["treatment_sha256"] or report["treatment_identity"] != identity
            or report["treatment_sha256"] != digest or receipt["learner_sha256"] != report["learner_sha256"]
            or (report["checkpoint_step"], report["seed"], report["batch_size"], report["samples_per_puzzle"])
               != (600, 42, 32, 8)):
        raise ValueError(f"{arm} terminal policy or eval budget mismatch")
    required = dict(arm=arm, lag=lag(arm), precision="nvfp4", rollout_precision="nvfp4", loss_mode="vanilla",
                    backward_precision="bf16", rope_theta=1000000, decoded_backward=arm in ("T01", "T04"),
                    act_four_over_six=arm in ("T02", "T04"), tm_layout=arm in ("T03", "T04"),
                    attn_bf16=arm in ("B01", "B03"), last2_bf16=arm == "B02")
    # Original T01–T04 receipts predate the two narrower layout flags.
    identity = {"attn_bf16": False, "last2_bf16": False, **identity}
    if not all(identity.get(key) == value for key, value in required.items()):
        raise ValueError(f"{arm} terminal treatment mismatch")


def current_receipt(data, arm, vm, commit):
    if data and (data.get("arm"), data.get("instance_id"), data.get("commit")) == (arm, vm["id"], commit):
        return data
    return None


def status(arm, commit, vm):
    if vm is None:
        return dict(arm=arm, vm=None, done=artifact(arm, commit, "complete.json"),
                    failed=artifact(arm, commit, "failed.json"))
    boot = current_receipt(artifact(arm, commit, "startup_ok.json"), arm, vm, commit)
    health = current_receipt(artifact(arm, commit, "status.json"), arm, vm, commit)
    fail = current_receipt(artifact(arm, commit, "failed.json"), arm, vm, commit)
    return dict(arm=arm, vm=vm, startup_ok=bool(boot), health=health, failed=fail)


def reconcile(arm, commit, vm, startup, digest, cycle):
    complete = artifact(arm, commit, "complete.json")
    if complete is not None:
        verify_completion(arm, commit, complete)
        if vm:
            release(arm, vm, commit)
        return "complete"
    failed = artifact(arm, commit, "failed.json")
    if failed and (failed["commit"], failed["arm"]) == (commit, arm):
        if vm is None or current_receipt(failed, arm, vm, commit):
            if vm:
                release(arm, vm, commit)
            print(f"{arm} failed during {failed['stage']}. Preserved diagnostics at {ROOT}/{ARMS[arm]}", flush=True)
            return "failed"
    if vm is None:
        create(arm, commit, startup, digest, cycle)
    elif vm["status"] == "TERMINATED":
        release(arm, vm, commit)
    return "pending"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("watch", "status"))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=None)
    args = parser.parse_args()
    selected = tuple(args.arms) if args.arms else tuple(ARMS)
    commit = git("rev-parse", "--verify", f"{args.commit}^{{commit}}").decode().strip()
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        if args.command == "status":
            machines = fleet(commit, selected)
            rows = pool.map(lambda arm: status(arm, commit, machines.get(arm)), selected)
            print(json.dumps(list(rows), indent=2))
            return
        state_path = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / LABEL
        state_path.mkdir(parents=True, exist_ok=True)
        if "B03" in selected and selected != ("B03",):
            parser.error("Run B03 with its dedicated watchdog")
        lock_name = "watch-b03.lock" if selected == ("B03",) else "watch.lock"
        with (state_path / lock_name).open("a") as lock, tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            startup, digest = publish(commit, Path(tmp))
            pending = set(selected)
            cycle = 0
            while pending:
                machines = fleet(commit, selected)
                jobs = {arm: pool.submit(reconcile, arm, commit, machines.get(arm), startup, digest, cycle)
                        for arm in sorted(pending)}
                for arm, job in jobs.items():
                    try:
                        disposition = job.result()
                    except Exception as error:
                        print(f"{arm} reconcile retry: {error}", flush=True)
                        continue
                    if disposition in ("failed", "complete"):
                        pending.remove(arm)
                cycle += 1
                if pending:
                    time.sleep(60)


if __name__ == "__main__":
    main()
