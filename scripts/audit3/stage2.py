"""Audit Stage 2 updates and export scheduled and terminal B3+B4 scores."""

import argparse
import ast
import base64
import concurrent.futures
import csv
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "gs://memorylayers/neon-chess-h100-50m/20261209/stage2-async-lag"
GC = [
    "/snap/bin/gcloud",
    "storage",
    "--account=tpu-runner@memory-layers.iam.gserviceaccount.com",
]
FILES = {"metrics.jsonl", "train.log", "complete.json", "full_eval.json", "config.yaml"}
STEP = re.compile(rb"\bstep:(\d+) - ([^\r\n]+)")
FIELD = re.compile(r"(?:^| - )([^: ]+):([-+.\deE]+)")
START = re.compile(rb"TaskRunner hostname:|Resuming from [^\r\n]*global_step_(\d+)")
VERSIONS = ("actor/learner_version", "actor/behavior_version", "actor/policy_lag")
K3 = "rollout_corr/kl_k3"


def terminal_b34(result):
    counts = [result["benchmark"][tier]["puzzles"] for tier in ("B3", "B4")]
    if counts != [267, 288] or result["samples_per_puzzle"] != 8:
        raise ValueError("Terminal B3/B4 benchmark size or sampling protocol changed")
    metrics = result["metrics"]
    return sum(
        metrics[f"val-chess/{tier}/pass@1"] * count
        for tier, count in zip(("B3", "B4"), counts)
    ) / sum(counts)


def fetch(cache):
    cache.mkdir(parents=True, exist_ok=True)
    listing = json.loads(subprocess.check_output([*GC, "ls", "--json", PREFIX + "/**"]))

    def copy(entry):
        url = entry["url"]
        obj = url.split("#")[0]
        dest = cache / Path(obj).parent.name / Path(obj).name
        dest.parent.mkdir(exist_ok=True)
        for attempt in range(5):
            meta = entry["metadata"]
            if (
                dest.exists()
                and base64.b64encode(hashlib.md5(dest.read_bytes()).digest()).decode()
                == meta["md5Hash"]
            ):
                break
            tmp = dest.with_suffix(dest.suffix + ".part")
            result = subprocess.run(
                [*GC, "cp", "--quiet", entry["url"], str(tmp)],
                check=False,
                capture_output=True,
            )
            if result.returncode == 0:
                tmp.replace(dest)
                if (
                    base64.b64encode(hashlib.md5(dest.read_bytes()).digest()).decode()
                    != meta["md5Hash"]
                ):
                    raise OSError(f"GCS content hash mismatch: {obj}")
                break
            # A live object can be replaced between listing and reading its generation.
            (entry,) = json.loads(subprocess.check_output([*GC, "ls", "--json", obj]))
        else:
            raise OSError(f"Could not capture a stable generation of {obj}")
        return {"url": entry["url"], "updated": meta["updated"], "md5": meta["md5Hash"]}

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        files = list(
            pool.map(
                copy, [e for e in listing if Path(e["metadata"]["name"]).name in FILES]
            )
        )
    (cache / "snapshot.json").write_text(json.dumps(files, indent=2) + "\n")
    return {x["url"].split("#")[0] for x in files}


def check(step, row, lag):
    expected = (step - 1, max(0, step - 1 - lag), min(step - 1, lag))
    return tuple(row.get(k) for k in VERSIONS) == expected


def truncate(mapping, keep):
    for key in [k for k in mapping if k > keep]:
        del mapping[key]


def read_run(folder, available=None):
    name = folder.name
    size, family, setting = name.split("_")
    lag = int(setting[3:])
    target = 800 if size == "20m" else 600
    metrics, scores, log_rows = {}, {}, {}
    rewinds, damaged, restores = [], [], []
    rows = warm = bad = log_bad = trace_errors = 0
    for n, line in enumerate((folder / "metrics.jsonl").read_bytes().splitlines(), 1):
        clean = line.lstrip(b"\0")
        if clean != line:
            damaged.append([n, len(line) - len(clean), "NUL prefix"])
        try:
            r = json.loads(clean)
        except (ValueError, UnicodeError):
            damaged.append([n, 0, "unreadable"])
            continue
        step = r["step"]
        bad += not check(step, r, lag)
        if metrics and step <= next(reversed(metrics)):
            rewinds.append([next(reversed(metrics)), step])
            truncate(metrics, step - 1)
        rows += 1
        warm += step <= lag
        metrics[step] = r

    log = (folder / "train.log").read_bytes()
    configs = re.findall(
        rb"(\{'actor_rollout_ref': .*?\}\}\})\r?\nusing customized reward",
        log,
        re.DOTALL,
    )

    def check_config(cfg):
        group = cfg["actor_rollout_ref"]
        learner = group["model"]["forward_precision"]
        policy = group["rollout"].get("forward_precision") or learner
        actor = group["actor"]
        expected_learner = "bf16" if family == "mismatch" else family
        expected_roll = "nvfp4" if family == "mismatch" else family
        actual = (
            learner,
            policy,
            int(group["rollout"]["policy_lag"]),
            cfg["data"]["train_batch_size"],
            group["rollout"]["n"],
            actor["policy_loss"]["loss_mode"],
            actor["use_rollout_log_probs"],
        )
        if actual != (expected_learner, expected_roll, lag, 16, 8, "vanilla", True):
            raise ValueError(f"{name}: unexpected settings {actual}")

    for raw in configs:
        check_config(ast.literal_eval(raw.decode()))
    starts = 0
    resume = None
    for m in re.finditer(START.pattern + b"|" + STEP.pattern, log):
        if m[2] is None:
            if m[1] is None:
                starts += 1
                resume = 0
            else:
                resume = int(m[1])
                restores.append(resume)
            continue
        step = int(m[2])
        r = {k: float(v) for k, v in FIELD.findall(m[3].decode(errors="replace"))}
        if resume is not None:
            truncate(log_rows, resume)
            truncate(scores, resume)
        training = "training/global_step" in r
        if training:
            if resume is not None and step != resume + 1:
                trace_errors += 1
            resume = None
            log_bad += not check(step, r, lag)
            log_rows[step] = r
        elif step == 0:
            scores.clear()
        if (training or step == 0) and "val-core/test_B3/reward/mean@1" in r:
            counts = []
            for tier, puzzles in [("B3", 267), ("B4", 287)]:
                value = r[f"val-core/test_{tier}/reward/mean@1"]
                hits = round(value * puzzles)
                if abs(hits / puzzles - value) > 0.000501:
                    raise ValueError((name, step, value, puzzles))
                counts.append(hits)
            scores[step] = sum(counts) / 554
    if b"filter dataset len: 554" not in log:
        raise ValueError(f"{name}: online validation denominator unverified")

    def exists(f):
        return (folder / f).is_file() and (
            available is None or f"{PREFIX}/{name}/{f}" in available
        )

    end = max(metrics, default=0)
    gaps = sorted(set(range(1, end + 1)) - metrics.keys())
    mismatches = [
        s
        for s in metrics.keys() & log_rows
        if metrics[s]["rollout_corr/policy_tokens"]
        != log_rows[s]["rollout_corr/policy_tokens"]
    ]
    complete = exists("complete.json")
    final = {}
    if exists("config.yaml"):
        import yaml

        check_config(yaml.safe_load((folder / "config.yaml").read_text()))
    if complete:
        if not (exists("full_eval.json") and exists("config.yaml")):
            raise ValueError(
                f"{name}: completion marker without terminal eval and config"
            )
        if end < target or set(log_rows) != set(range(1, end + 1)):
            raise ValueError(
                f"{name}: incomplete trace for terminal checkpoint {target} or logged end {end}"
            )
        marker = json.loads((folder / "complete.json").read_text())
        final = json.loads((folder / "full_eval.json").read_text())
        learner = "bf16" if family == "mismatch" else family
        rollout = "nvfp4" if family == "mismatch" else family
        if (marker["run"], marker["lag"], marker["steps"], marker["precision"]) != (
            name,
            lag,
            target,
            learner,
        ):
            raise ValueError(f"{name}: inconsistent completion marker")
        if (
            final["checkpoint_step"],
            final["lag"],
            final["precision"],
            (final.get("rollout_precision") or final["precision"]),
        ) != (target, lag, learner, rollout):
            raise ValueError(f"{name}: inconsistent final evaluator")
    common = [metrics[s][K3] for s in range(65, 201) if s in metrics]
    summary = {
        "run": name,
        "log_configs": len(configs),
        "rows": rows,
        "end": end,
        "target_steps": target,
        "post_target_steps": sorted(step for step in metrics if step > target),
        "benchmark_step": final.get("checkpoint_step"),
        "final_b34": terminal_b34(final) if final else None,
        "complete": complete,
        "warmup_rows": warm,
        "violations": bad,
        "log_violations": log_bad,
        "gaps": gaps,
        "nul_or_bad": damaged,
        "rewinds": rewinds,
        "log_attempts": starts,
        "log_restores": restores,
        "first_update_errors": trace_errors,
        "unique_log_steps": len(log_rows),
        "last_log_step": max(log_rows, default=0),
        "overlapping_policy_token_mismatches": mismatches,
        "k3_65_200": statistics.mean(common) if len(common) == 136 else None,
        "score200": scores.get(200),
        "final_overall": final.get("metrics", {}).get("val-chess/overall/pass@1"),
    }
    ordinary = [log_rows[s] for s in range(65, 201) if s % 50 and s in log_rows]
    if ordinary:
        summary["median_nonvalidation_steps_65_200"] = {
            k: statistics.median(r[k] for r in ordinary)
            for k in (
                "timing_s/gen",
                "timing_s/update_actor",
                "timing_s/step",
                "rollout_corr/policy_tokens",
                "perf/total_num_tokens",
            )
        }
    return summary, [
        {"size": size, "precision": family, "lag": lag, "step": s, "reward": r}
        for s, r in sorted(scores.items())
        if s <= target
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--curves", type=Path, required=True)
    ap.add_argument(
        "--terminal-curves",
        type=Path,
        help="write terminal unfiltered B3+B4 pass@1 for completed runs and lag-zero anchors",
    )
    args = ap.parse_args()
    available = fetch(args.cache) if args.fetch else None
    snapshot = args.cache / "snapshot.json"
    if snapshot.exists():
        available = {r["url"].split("#")[0] for r in json.loads(snapshot.read_text())}
    summaries, curves, terminal = [], [], []
    for folder in sorted(args.cache.glob("*_lag*")):
        row, data = read_run(folder, available)
        summaries.append(row)
        curves.extend(data)
        if row["complete"]:
            size, family, setting = folder.name.split("_")
            terminal.append(
                {
                    "size": size,
                    "precision": family,
                    "lag": int(setting[3:]),
                    "step": row["benchmark_step"],
                    "reward": row["final_b34"],
                }
            )
    # Same filtered online metric and recipe in the matched, lag-zero Stage 1 anchors.
    anchors = {
        f"{s}_{budget}_{p}"
        for s, budget in [("20m", "11B"), ("50m", "9.2B")]
        for p in ["bf16", "nvfp4"]
    }
    for r in csv.DictReader(
        (ROOT / "results/pavel_repro/validation.csv").read_text().splitlines()
    ):
        if r["name"] in anchors:
            size, _, family = r["name"].split("_")
            curves.append(
                {
                    "size": size,
                    "precision": family,
                    "lag": 0,
                    "step": int(r["step"]),
                    "reward": (int(r["B3_hits"]) + int(r["B4_hits"])) / 554,
                }
            )
    print(json.dumps(summaries, indent=2, allow_nan=False), flush=True)
    for r in summaries:
        if (
            r["violations"]
            or r["log_violations"]
            or r["gaps"]
            or r["first_update_errors"]
            or r["overlapping_policy_token_mismatches"]
            or r["log_configs"] != r["log_attempts"]
            or any(reason == "unreadable" for _, _, reason in r["nul_or_bad"])
        ):
            raise ValueError(f"Review {r['run']} before refreshing curves")
    outputs = [(args.curves, curves)]
    if args.terminal_curves:
        for name in sorted(anchors):
            size, _, family = name.split("_")
            path = ROOT / "results/stage1_sync_rl" / name / "full_eval.json"
            result = json.loads(path.read_text())
            if result["precision"] != family or result["lag"] != 0:
                raise ValueError(f"{name}: inconsistent lag-zero anchor")
            terminal.append(
                {
                    "size": size,
                    "precision": family,
                    "lag": 0,
                    "step": result["checkpoint_step"],
                    "reward": terminal_b34(result),
                }
            )
        outputs.append((args.terminal_curves, terminal))
    for path, values in outputs:
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(
                out,
                fieldnames=["size", "precision", "lag", "step", "reward"],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(values)


if __name__ == "__main__":
    main()
