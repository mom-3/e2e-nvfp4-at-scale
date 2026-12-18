"""Submit the four in-place chess lanes as Compute Engine Flex-start VMs."""

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]


def run_cmd(argv, *, timeout=90, checked=True):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if checked and result.returncode:
        raise RuntimeError(f"{shlex.join(argv[:5])} failed: {result.stderr.strip()}")
    return result


PROJECT = "memory-layers"
ZONE = "europe-west4-a"
ACCOUNT = "tpu-runner@memory-layers.iam.gserviceaccount.com"
MODES = ("bf16", "e4m3", "nvfp4", "e4m6")
CONFIG = ROOT / ".git" / "neon-gcloud"
GCLOUD = ["gcloud", "--quiet", f"--account={ACCOUNT}"]


def gce(*args):
    return [*GCLOUD, "compute", *args, f"--project={PROJECT}", f"--zone={ZONE}"]


def create(name, startup):
    return gce(
        "instances", "create", name, "--async", "--machine-type=ct6e-standard-4t",
        "--image-project=ubuntu-os-accelerator-images",
        "--image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e",
        "--provisioning-model=FLEX_START", "--maintenance-policy=TERMINATE", "--no-address",
        "--instance-termination-action=STOP", "--max-run-duration=10h",
        "--request-valid-for-duration=2h", f"--service-account={ACCOUNT}",
        "--scopes=https://www.googleapis.com/auth/cloud-platform",
        "--boot-disk-size=100GB", "--labels=neon-study=inplace-chess",
        f"--metadata-from-file=startup-script={startup}",
    )


def build_bundle(data, destination):
    expected = ("pretrain", "cot", "benchmark", "rl-train.parquet", "rl-eval.parquet")
    if any(not (data / name).exists() for name in expected) or not any((data / "cot").rglob("*.json*")):
        raise ValueError("The original trainers' pretrain, CoT, benchmark and RL inputs are required")
    snapshot = subprocess.check_output(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(snapshot)) as repo, tarfile.open(destination, "w:gz") as archive:
        for member in repo:
            if member.name == "overnight" or member.name.startswith("overnight/"):
                continue
            payload = repo.extractfile(member) if member.isfile() else None
            member.name = f"repo/{member.name}"
            archive.addfile(member, payload)
        for name in expected:
            archive.add(data / name, arcname=f"data/{name}")
    with destination.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()



def render_results(report, base, header, statuses, completed, diagnostics, state):
    lines = [
        header,
        "| Precision | VM status | Pretrain UTC | SFT UTC | GRPO lags complete |",
        "|---|---|---|---|---|",
    ]
    for mode, status in statuses.items():
        lags = ", ".join(lag for lag in ("0", "4", "16") if (mode, f"rl-{lag}") in completed) or "—"
        lines.append(f"| {mode} | {status} | {completed.get((mode, 'pretrain'), '—')} | "
                     f"{completed.get((mode, 'sft'), '—')} | {lags} |")
    if diagnostics:
        lines += [
            "",
            "| Precision | Lag | Update | KL | ESS fraction | Weight drift | Logit drift | B1 | B2 | B3 | B4 | B5 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for (mode, stage), last in sorted(diagnostics.items()):
            keys = ("rollout_corr/kl_k1", "rollout_corr/ess_fraction",
                    "actor/weight_drift_rel_l2", "actor/logit_drift_rel_l2")
            values = [f"{last[key]:.5g}" if key in last else "—" for key in keys]
            tiers = []
            for tier in ("B1", "B2", "B3", "B4", "B5"):
                root = f"val-chess/{tier}"
                count = last.get(f"{root}/puzzles", 0)
                p1 = last.get(f"{root}/pass@1")
                tiers.append(f"{p1:.0%} (n={count:.0f})" if p1 is not None else "—")
            lines.append("| " + " | ".join([mode, stage.removeprefix("rl-"), str(last["step"]), *values, *tiers]) + " |")
    lines += ["", f"Per-update JSONL and worker logs are in `{state}`.", ""]
    temporary = report.with_suffix(".flex.tmp")
    temporary.write_text(base.rstrip() + "\n" + "\n".join(lines), encoding="utf-8")
    temporary.replace(report)


def monitor(names, uri, state, submitted):
    stages = ("pretrain", "sft", "rl-0", "rl-4", "rl-16")
    report = ROOT / "docs/experiments/overnight-results.md"
    header = "\n## In-place Flex-start queue\n"
    base = report.read_text().split(header, 1)[0] if report.exists() else "# Overnight chess pilot\n"
    statuses = {mode: "Submitted" if mode in submitted else "Request failed" for mode in names}
    completed, diagnostics = {}, {}
    terminal = set(names) - set(submitted)
    started = time.monotonic()
    deadline = started + 12 * 3600
    render_results(report, base, header, statuses, completed, diagnostics, state)
    while len(terminal) < len(names) and time.monotonic() < deadline:
        for mode, name in names.items():
            if mode in terminal:
                continue
            remote = f"{uri}/{mode}"
            objects = run_cmd([*GCLOUD, "storage", "ls", remote + "/"], checked=False)
            names_on_disk = set(objects.stdout.splitlines())
            for stage in stages:
                if (mode, stage) in completed or f"{remote}/{stage}.done" not in names_on_disk:
                    continue
                result = run_cmd([*GCLOUD, "storage", "cat", f"{remote}/{stage}.done"])
                if stage.startswith("rl-"):
                    output = state / f"{mode}-{stage}.jsonl"
                    run_cmd([*GCLOUD, "storage", "cp", f"{remote}/{stage}.jsonl", str(output)])
                    rows = [json.loads(line) for line in output.read_text().splitlines()]
                    diagnostics[mode, stage] = rows[-1]
                completed[mode, stage] = result.stdout.strip()
            status = run_cmd(gce("instances", "describe", name, "--format=value(status)"), checked=False)
            if status.returncode == 0:
                statuses[mode] = status.stdout.strip()
            elif statuses[mode] == "Submitted" and time.monotonic() - started > 2.1 * 3600:
                statuses[mode] = "Unallocated"
                terminal.add(mode)
                continue
            if f"{remote}/exit.status" in names_on_disk:
                exit_status = run_cmd([*GCLOUD, "storage", "cat", f"{remote}/exit.status"]).stdout.strip()
                statuses[mode] += f" (exit {exit_status})"
            if statuses[mode].startswith("TERMINATED"):
                terminal.add(mode)
                log = run_cmd([*GCLOUD, "storage", "cp", f"{remote}/worker.log", str(state / f"{mode}.log")],
                              checked=False, timeout=180)
                if log.returncode:
                    serial = run_cmd(gce("instances", "get-serial-port-output", name), checked=False)
                    (state / f"{mode}-serial.log").write_text(serial.stdout or serial.stderr)
        render_results(report, base, header, statuses, completed, diagnostics, state)
        if len(terminal) < len(names):
            time.sleep(25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--bucket-prefix", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,20}[a-z0-9])?", args.session):
        parser.error("Expected an alphanumeric session ID with optional interior hyphens")
    if not re.fullmatch(r"gs://[a-z0-9._/-]+", args.bucket_prefix):
        parser.error("Expected a private GCS bucket prefix")
    names = {mode: f"neon-chess-flex-{args.session}-{mode}" for mode in MODES}
    if not args.execute:
        print(json.dumps([create(name, Path(f"{mode}-startup.sh")) for mode, name in names.items()], indent=2))
        return
    # Keep the credential selection isolated from other jobs using gcloud on this machine.
    os.environ["CLOUDSDK_CONFIG"] = str(CONFIG)
    with (ROOT / ".git" / "neon-flex.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, names)


def execute(args, names):
    run_cmd(gce("machine-types", "describe", "ct6e-standard-4t", "--format=value(name)"))
    existing = run_cmd([*GCLOUD, "compute", "instances", "list", f"--project={PROJECT}",
                        f"--zones={ZONE}", "--format=value(name)"]).stdout.splitlines()
    if any(name.startswith("neon-chess-flex-") for name in existing):
        raise RuntimeError("An earlier Flex chess VM exists; reconcile it before creating another batch")
    state = ROOT / ".git" / "neon-flex" / args.session
    state.mkdir(parents=True, exist_ok=False)
    bundle = state / "bundle.tar.gz"
    digest = build_bundle(args.assets, bundle)
    uri = f"{args.bucket_prefix.rstrip('/')}/{args.session}"
    blob = f"{uri}/bundle-{digest}.tar.gz"
    run_cmd([*GCLOUD, "storage", "cp", str(bundle), blob], timeout=400)
    template = subprocess.check_output(
        ["git", "show", "HEAD:scripts/chess_flex/bootstrap.sh"], cwd=ROOT, text=True,
    )
    requests = []
    for mode, name in names.items():
        startup = state / f"{mode}-startup.sh"
        startup.write_text("#!/usr/bin/env bash\nset -- " + shlex.join((mode, blob, uri, digest)) + "\n" + template)
        requests.append(create(name, startup))
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda command: run_cmd(command, checked=False), requests))
    for request, result in zip(requests, results, strict=True):
        print(request[6], result.stdout or result.stderr, flush=True)
    accepted = {mode: name for (mode, name), result in zip(names.items(), results, strict=True)
                if result.returncode == 0}
    (state / "requests.json").write_text(json.dumps({
        mode: {"vm": name, "accepted": mode in accepted, "detail": result.stdout or result.stderr}
        for (mode, name), result in zip(names.items(), results, strict=True)
    }, indent=2))
    monitor(names, uri, state, accepted)
    if len(accepted) != len(names):
        raise RuntimeError("At least one Flex-start request failed. Inspect the printed per-VM results.")


if __name__ == "__main__":
    main()
