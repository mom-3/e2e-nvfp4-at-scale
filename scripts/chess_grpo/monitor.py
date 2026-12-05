"""Report GCS metrics and hand off completed Spot sweeps to the 160-step phase."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from metrics import TIERS, validate_rows


PROJECT = "memorylayers"
ACCOUNT = "tpu-runner@memory-layers.iam.gserviceaccount.com"
BASE = "gs://memorylayers/neon-chess-h100-50m/20261204"
PREVIOUS_PREFIX = f"{BASE}/grpo"
PREFIX = f"{BASE}/grpo-160"
VMS = {"bf16": ("neon-grpo-bf16", "us-central1-a"), "nvfp4": ("neon-grpo-nvfp4", "us-central1-c")}
PREVIOUS_LAGS = (0, 2, 4, 8, 16, 32)
LAGS = (*PREVIOUS_LAGS, 64)
STEPS = 160
TEST_FREQ = 8
LAGS_BY_PREFIX = {PREVIOUS_PREFIX: PREVIOUS_LAGS}


def gcloud(*args):
    return subprocess.check_output(["gcloud", *args, f"--account={ACCOUNT}"], text=True, timeout=180)


def vm_command(precision, command, *args):
    name, zone = VMS[precision]
    return gcloud("compute", "instances", command, name, f"--project={PROJECT}", f"--zone={zone}", *args)


def objects_at(prefix):
    try:
        return set(gcloud("storage", "ls", "--recursive", f"{prefix}/").splitlines())
    except subprocess.CalledProcessError as error:
        probe = subprocess.run(
            ["gcloud", "storage", "ls", "--recursive", f"{prefix}/", f"--account={ACCOUNT}"],
            capture_output=True, text=True, timeout=180,
        )
        if probe.returncode == 0:
            return set(probe.stdout.splitlines())
        if "One or more URLs matched no objects" in probe.stderr:
            return set()
        raise error


def arm_path(prefix, precision, lag):
    return f"{prefix}/{precision}/lag-{lag}/seed-42"


def read_arm(prefix, arm, objects, steps, test_freq):
    root = arm_path(prefix, *arm)
    metrics = f"{root}/metrics.jsonl"
    full_eval = f"{root}/full_eval.json"
    rows = []
    if metrics in objects:
        text = gcloud("storage", "cat", metrics)
        rows = [json.loads(line) for line in text.splitlines(keepends=True) if line.endswith("\n")]
        validate_rows(rows, arm[1], steps=steps, test_freq=test_freq, require_k3=steps == 160)
    full = json.loads(gcloud("storage", "cat", full_eval)) if full_eval in objects else None
    return rows, full


def handoff(precision, instance, prefix, bundle):
    name, zone = VMS[precision]
    settings = {item["key"]: item.get("value") for item in instance.get("metadata", {}).get("items", [])}
    status = instance["status"]
    if bundle and settings.get("grpo-prefix") != prefix:
        startup = Path(__file__).with_name("startup.sh").resolve()
        vm_command(
            precision, "add-metadata", f"--metadata=grpo-prefix={prefix},grpo-bundle={bundle}",
            f"--metadata-from-file=startup-script={startup}",
        )
        if status == "RUNNING":
            gcloud(
                "compute", "ssh", name, f"--project={PROJECT}", f"--zone={zone}", "--internal-ip", "--quiet",
                "--command=sudo -n systemctl restart --no-block google-startup-scripts.service",
            )
        print(f"Handoff configured for {precision} at {prefix}", flush=True)
    if status == "TERMINATED":
        vm_command(precision, "start", "--quiet")
        status = "STARTING"
    return status


def render(report, prefix, arms, objects, vm_states, steps, test_freq):
    lines = [
        "# Stage 2 GRPO lag sweep",
        "",
        f"Last checked {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}.",
        "",
        f"Each new arm starts from its 50M SFT export and runs {steps} learner updates at seed 42. "
        "The Spot A100 VMs run up to three arms each under CUDA MPS, with four training prompts "
        "and eight sampled responses per prompt. Each arm uses its exact delayed policy snapshot.",
        "",
        f"The 20-puzzle panel is evaluated every {test_freq} updates. The full benchmark covers all "
        "five tiers and starts once all seven lags finish training on that VM. "
        "The k3 KL uses a positive log-ratio cap of 20.",
        "",
        f"Artifacts are under `{prefix}/{{precision}}/lag-{{S}}/seed-42/`.",
        "",
        "| Precision | VM | Zone | VM status | Prior 48-step arms complete |",
        "|---|---|---|---|---:|",
    ]
    for precision, (name, zone) in VMS.items():
        status, prior = vm_states[precision]
        lines.append(f"| {precision.upper()} | `{name}` | {zone} | {status} | {prior}/{len(PREVIOUS_LAGS)} |")
    lines += [
        "",
        "| Precision | Lag | Archived updates | Status | Panel Pass@1 | Panel Pass@8 | KL k3 | ESS fraction | Weight drift | Logit drift |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (precision, lag), (rows, full) in arms.items():
        root = arm_path(prefix, precision, lag)
        latest = rows[-1] if rows else {}
        panel = next((row for row in reversed(rows) if "val-chess/overall/pass@8" in row), {})
        status = "Complete" if full else "Awaiting full eval" if f"{root}/complete.json" in objects else "Running" if rows else "Queued"
        values = [panel.get(f"val-chess/overall/pass@{k}") for k in (1, 8)]
        values += [latest.get(key) for key in (
            "rollout_corr/kl_k3", "rollout_corr/ess_fraction", "actor/weight_drift_rel_l2", "actor/logit_drift_rel_l2",
        )]
        cells = " | ".join(f"{value:.5g}" if value is not None else "—" for value in values)
        lines.append(f"| {precision.upper()} | {lag} | {len(rows)}/{steps} | {status} | {cells} |")
    evaluated = [(arm, full) for arm, (_, full) in arms.items() if full]
    if evaluated:
        lines += [
            "", "Full benchmark Pass@1 / Pass@8.", "",
            "| Precision | Lag | Overall | B1 | B2 | B3 | B4 | B5 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for (precision, lag), full in evaluated:
            metrics = full["metrics"]
            cells = " | ".join(
                f"{metrics[f'val-chess/{tier}/pass@1']:.3f} / {metrics[f'val-chess/{tier}/pass@8']:.3f}"
                for tier in ("overall", *TIERS[1:])
            )
            lines.append(f"| {precision.upper()} | {lag} | {cells} |")
    temp = report.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(report)


def refresh(args):
    prefix = args.prefix.rstrip("/")
    lags = LAGS_BY_PREFIX.get(prefix, LAGS)
    objects = objects_at(prefix)
    previous = objects_at(PREVIOUS_PREFIX) if prefix != PREVIOUS_PREFIX else objects
    keys = [(precision, lag) for precision in VMS for lag in lags]
    with ThreadPoolExecutor(max_workers=4) as pool:
        reads = {key: pool.submit(read_arm, prefix, key, objects, args.steps, args.test_freq) for key in keys}
        arms = {key: read.result() for key, read in reads.items()}

    statuses = {}
    all_complete = True
    for precision in VMS:
        prior = sum(f"{arm_path(PREVIOUS_PREFIX, precision, lag)}/complete.json" in previous for lag in PREVIOUS_LAGS)
        done = all(
            f"{arm_path(prefix, precision, lag)}/complete.json" in objects
            and len(arms[(precision, lag)][0]) == args.steps
            and (arms[(precision, lag)][1] or prefix == PREVIOUS_PREFIX)
            for lag in lags
        )
        all_complete &= done
        instance = json.loads(vm_command(precision, "describe", "--format=json"))
        status = instance["status"]
        if args.watch and not done:
            try:
                if args.bundle and prior == len(PREVIOUS_LAGS):
                    status = handoff(precision, instance, prefix, args.bundle)
                elif status == "TERMINATED":
                    vm_command(precision, "start", "--quiet")
                    status = "STARTING"
            except subprocess.CalledProcessError as error:
                print(f"Spot handoff/start retry for {precision}: {error}", flush=True)
        if args.watch and status == "RUNNING" and done:
            vm_command(precision, "stop", "--quiet")
            status = "TERMINATED"
        statuses[precision] = status, prior
    render(args.report, prefix, arms, objects, statuses, args.steps, args.test_freq)
    return all_complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("grpo-lag-sweep.md"))
    parser.add_argument("--prefix", default=PREFIX)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--test-freq", type=int, default=TEST_FREQ)
    parser.add_argument("--bundle", help="GCS bundle installed after the prior phase completes")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            if refresh(args) or not args.watch:
                return
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if not args.watch:
                raise
            print(error, flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
