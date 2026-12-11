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
import re
from pathlib import Path
import subprocess
import tempfile
import time

from arms import ARMS, LOSS, ROOT, lag, vm_name
from math_gate import MATH_ARMS, SFT_SHA, validate_decision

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
    if any(s in message.lower() for s in ("401","403","forbidden","permission denied")):
        return False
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


def expected_treatment(arm, tiling):
    """Independently reconstruct the scientific treatment that the controller authorized."""
    if arm not in ARMS or tiling not in ("bounded", "pilot") or (arm not in MATH_ARMS and tiling != "pilot"):
        raise ValueError("Invalid arm or decode treatment")
    native = dict(backend="native", compute_dtype="native", key_extent=0)
    attention = dict(
        backend="math" if arm in MATH_ARMS else "native",
        compute_dtype="fp64" if arm in ("A09", "A11") else "native",
        key_extent=2048 if arm == "A13" else 0,
    )
    if tiling == "bounded":
        attention["decode_tiling"] = tiling
    loss = LOSS.get(arm, "vanilla")
    return dict(
        schema=2,
        arm=arm,
        precision="nvfp4",
        rollout_precision="nvfp4",
        backward_precision="bf16",
        loss_mode=loss,
        clip_ratio_low=0.2,
        clip_ratio_high=1e10 if arm == "A06" else 0.2,
        clip_ratio_c=3.0,
        tis_cap=2 if loss in ("tis2", "tis2_sc") else None,
        lag=lag(arm),
        attention=attention,
        ref_attention=native,
        attn_decode_tiling=tiling,
        ref_attn_decode_tiling="pilot",
        collect_full_log_probs=arm == "A07",
        rope_theta=1_000_000,
        rollout_seed=42,
        sft_weights_sha256=SFT_SHA,
        sft_config_sha256="78f2e4a772426f3ca9d4d6ba025168b1a01fc5fcd2ba0faf30e4fe68fbdb0bca",
    )


def signature(treatment):
    return hashlib.sha256(
        json.dumps(treatment, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def verified_final(arm, commit, files):
    """Verify the actual GCS artifacts before releasing the instance and marking the run complete."""
    with tempfile.TemporaryDirectory() as directory:
        base = f"{ROOT}/{arm}/_revisions/{commit}"
        gc("storage", "cp", *[f"{base}/{name}" for name in files], directory)
        for name, manifest in files.items():
            data = (Path(directory) / name).read_bytes()
            if len(data) != manifest["bytes"] or hashlib.sha256(data).hexdigest() != manifest["sha256"]:
                raise ValueError(f"{arm} integrity failure for {name}")
        return json.loads((Path(directory) / "full_eval.json").read_text())


def verify_completion(arm, commit, done):
    files = done.get("artifacts", {})
    required = {f"step_{s}.pt" for s in (1, 49, 50, 199, 200, 599, 600)}
    snapshots = done.get("snapshots", {})
    if (
        (done.get("arm"), done.get("commit"), done.get("steps"), done.get("seed")) != (arm, commit, 600, 42)
        or done.get("condition") != ARMS[arm]
        or not str(done.get("instance_id", "")).isdigit()
        or set(files) != {"full_eval.json", "metrics.jsonl", "train.log", "config.yaml"}
        or not all(v["bytes"] > 0 and re.fullmatch(r"[a-f0-9]{64}", v["sha256"]) for v in files.values())
        or set(snapshots) != required
        or not all(type(v) is int and v > 0 for v in snapshots.values())
        or not re.fullmatch(r"[a-f0-9]{64}", done.get("config_sha256", ""))
    ):
        raise ValueError(f"Invalid completion receipt for {arm}")
    if arm in MATH_ARMS:
        prefix = f"{commit}/math-gate"
        decision = artifact("_cohort", f"{prefix}/decision.json")
        if decision is None:
            raise ValueError(f"{arm} lacks a revision-wide parity decision")
        choice = validate_decision(
            decision, lambda vote: artifact("_cohort", f"{prefix}/{vote}.json"), commit
        )
    else:
        choice = "pilot"
    expected = expected_treatment(arm, choice)
    digest = signature(expected)

    def check(record):
        if (
            record.get("treatment_sha256") != digest
            or signature(record.get("treatment_identity")) != digest
            or record.get("loss_mode") != expected["loss_mode"]
            or record.get("backward_precision") != "bf16"
        ):
            raise ValueError(f"{arm} terminal treatment differs from the authorized recipe")

    check(done)
    report = verified_final(arm, commit, files)
    check(report)
    if not re.fullmatch("[0-9a-f]{64}", done.get("learner_sha256", "")) or done[
        "learner_sha256"
    ] != report.get("learner_sha256"):
        raise ValueError(f"Final learner digest mismatch for {arm}")
    if (
        report.get("checkpoint_step"),
        report.get("seed"),
        report.get("batch_size"),
        report.get("samples_per_puzzle"),
    ) != (600, 42, 32, 8):
        raise ValueError(f"Invalid step or evaluation budget in {arm} terminal benchmark")


def reconcile(arm, commit, machines, startup, checksum, iteration):
    vm = machines.get(vm_name(arm))
    done = artifact(arm, f"_revisions/{commit}/complete.json")
    if done:
        verify_completion(arm,commit,done)
        if vm:
            # A late completion from a preempted producer can arrive after its replacement starts.
            # The verified result completes this arm/revision; delete_worker rechecks the live ID and labels.
            delete_worker(arm, vm, commit)
        return "complete"
    failed = artifact(arm, f"_revisions/{commit}/failed.json")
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
        complete = artifact(arm, f"_revisions/{commit}/complete.json")
        failed = None if complete else artifact(arm, f"_revisions/{commit}/failed.json")
        return dict(arm=arm, vm=None, receipt=complete or failed)
    health = artifact(arm, f"_revisions/{commit}/status.json")
    if health and (health["instance_id"], health["commit"]) != (vm["id"], commit):
        health = None
    startup = artifact(arm, f"_revisions/{commit}/startup_ok.json")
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
        # A revision-scoped pause survives controller restarts and leaves status readable.
        paused = {arm for arm in ARMS if (state_dir / commit / f"{arm}.paused").is_file()}
        if paused:
            print(f"Skipping paused arms for {commit}: {sorted(paused)}", flush=True)
        pending = set(ARMS) - paused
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
