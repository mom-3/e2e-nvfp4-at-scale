"""Track the Stage 2 sweep from its GCS artifacts and resume interrupted Spot VMs."""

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
PREFIX = "gs://memorylayers/neon-chess-h100-50m/20261204/grpo"
VMS = {"bf16": ("neon-grpo-bf16", "us-central1-a"), "nvfp4": ("neon-grpo-nvfp4", "us-central1-c")}
LAGS = (0, 2, 4, 8, 16, 32)
STEPS = 48


def gcloud(*args):
    return subprocess.check_output(
        ["gcloud", *args, f"--account={ACCOUNT}"], text=True, timeout=120,
    )


def vm_command(precision, command, *args):
    name, zone = VMS[precision]
    return gcloud("compute", "instances", command, name, f"--project={PROJECT}", f"--zone={zone}", *args)


def read_arm(key, objects):
    precision, lag = key
    root = f"{PREFIX}/{precision}/lag-{lag}/seed-42"
    metrics = f"{root}/metrics.jsonl"
    if metrics not in objects:
        return []
    text = gcloud("storage", "cat", metrics)
    rows = [json.loads(line) for line in text.splitlines(keepends=True) if line.endswith("\n")]
    validate_rows(rows, lag)
    return rows


def render(report, futures, objects, vm_states):
    lines = [
        "# Stage 2 GRPO lag sweep",
        "",
        f"Last checked {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}.",
        "",
        "Each arm starts from the matching 50M H100 SFT export and runs 48 learner updates at seed 42. "
        "The two Spot A100 40 GB VMs run up to two unfinished arms concurrently with CUDA MPS. "
        "The single-GPU worker "
        "replays the exact delayed behavior snapshot for each rollout and uses the sampled token "
        "log probabilities in GRPO. The jobs measure policy staleness under controlled lag.",
        "",
        "The 20-puzzle held-out panel contains four puzzles per tier and uses eight samples per puzzle "
        "after each update. These evaluation rollouts add compute. KL and ESS use learner and behavior "
        "log probabilities on policy tokens in the training rollout. Drift compares consecutive "
        "learner weights and FP32 logits on a fixed probe.",
        "",
        "The A100 runs NVFP4 forward emulation with BF16 matmuls, FP32 master weights and AdamW.",
        "",
        "The optimized workers keep four training prompts and eight samples per prompt. They process "
        "the 32 rollouts in one actor microbatch and preserve the original eight-sample loss groups. "
        "Validation processes all 20 puzzles in one batch. Completed arms retain the original settings "
        "and archives. In-progress arms resume from their last checkpoint.",
        "",
        f"Artifacts are under `{PREFIX}/{{precision}}/lag-{{S}}/seed-42/`.",
        "",
        "| Precision | Spot VM | Zone | VM status |",
        "|---|---|---|---|",
    ]
    for precision, (name, zone) in VMS.items():
        lines.append(f"| {precision.upper()} | `{name}` | {zone} | {vm_states[precision]} |")
    lines += [
        "",
        "| Precision | Lag | Archived updates | Status | Pass@1 | Pass@8 | KL | ESS fraction | Weight drift | Logit drift |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (precision, lag), rows in futures.items():
        entry = f"{PREFIX}/{precision}/lag-{lag}/seed-42/complete.json"
        latest = rows[-1] if rows else {}
        status = "Complete" if entry in objects else "Running" if rows else "Queued"
        columns = (
            "val-chess/overall/pass@1", "val-chess/overall/pass@8", "rollout_corr/kl_k1",
            "rollout_corr/ess_fraction", "actor/weight_drift_rel_l2", "actor/logit_drift_rel_l2",
        )
        values = [f"{latest[key]:.5g}" if key in latest else "—" for key in columns]
        lines.append(f"| {precision.upper()} | {lag} | {len(rows)}/{STEPS} | {status} | {' | '.join(values)} |")
    scored = [(arm, rows[-1]) for arm, rows in futures.items() if rows]
    if scored:
        lines += [
            "",
            "Latest tier results show Pass@1 / Pass@8.",
            "",
            "| Precision | Lag | B1 | B2 | B3 | B4 | B5 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for (precision, lag), latest in scored:
            values = [
                f"{latest[f'val-chess/{tier}/pass@1']:.3f} / {latest[f'val-chess/{tier}/pass@8']:.3f}"
                for tier in TIERS[1:]
            ]
            lines.append(f"| {precision.upper()} | {lag} | {' | '.join(values)} |")
    temp = report.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(report)


def refresh(report, maintain):
    objects = set(gcloud("storage", "ls", "--recursive", PREFIX).splitlines())
    arms = [(precision, lag) for precision in VMS for lag in LAGS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        requests = {arm: pool.submit(read_arm, arm, objects) for arm in arms}
        rows = {arm: request.result() for arm, request in requests.items()}

    statuses = {}
    all_complete = True
    for precision in VMS:
        done = all(
            f"{PREFIX}/{precision}/lag-{lag}/seed-42/complete.json" in objects and len(rows[(precision, lag)]) == STEPS
            for lag in LAGS
        )
        all_complete &= done
        status = vm_command(precision, "describe", "--format=value(status)").strip()
        if maintain and status == "TERMINATED" and not done:
            try:
                vm_command(precision, "start", "--quiet")
                status = "STARTING"
            except subprocess.CalledProcessError as error:
                print(f"Spot capacity retry for {precision}: {error}", flush=True)
        if maintain and status == "RUNNING" and done:
            vm_command(precision, "stop", "--quiet")
            status = "TERMINATED"
        statuses[precision] = status
    render(report, rows, objects, statuses)
    return all_complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("grpo-lag-sweep.md"))
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            if refresh(args.report, args.watch) or not args.watch:
                return
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if not args.watch:
                raise
            print(error, flush=True)
        time.sleep(60)


if __name__ == "__main__":
    main()
