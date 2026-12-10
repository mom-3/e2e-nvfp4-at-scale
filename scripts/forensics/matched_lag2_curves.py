"""Align the two 50M lag-two runs with both lag-zero runs on the same optimizer updates."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from curves import FIELD, STEP, history
from earlier_grpo import load_inventory
from fetch import CACHE, GC, PREFIX, ROOT

OUT = ROOT / "results/forensics"
SNAPSHOT = CACHE / "lag2_matched"
FOLDER = "50m_nvfp4_lag2"


def snapshot():
    uri = f"{PREFIX}/20261209/stage2-async-lag/{FOLDER}/"
    listing = subprocess.check_output(
        [*GC, "ls", "--long", "--all-versions", uri + "**"]
    )
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    staged_catalog = SNAPSHOT / "snapshot.next.txt"
    staged_catalog.write_bytes(listing)
    records = load_inventory(staged_catalog)
    dest = SNAPSHOT / FOLDER
    dest.mkdir(parents=True, exist_ok=True)

    def copy(name):
        record = max(
            (r for r in records if r["uri"] == uri + name),
            key=lambda r: int(r["generation"]),
        )
        path = SNAPSHOT / "generations" / record["generation"] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            temporary = path.with_suffix(path.suffix + ".part")
            subprocess.run(
                [
                    *GC,
                    "cp",
                    "--quiet",
                    record["uri"] + "#" + record["generation"],
                    str(temporary),
                ],
                check=True,
            )
            assert temporary.stat().st_size == record["bytes"]
            temporary.replace(path)
        return path

    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(copy, ["train.log", "metrics.jsonl"]))
    for path in paths:
        link = dest / (path.name + ".link")
        link.unlink(missing_ok=True)
        link.hardlink_to(path)
        link.replace(dest / path.name)
    staged_catalog.replace(SNAPSHOT / "snapshot.txt")


def terminal_stage(folder):
    last_metric = 0
    for line in (folder / "metrics.jsonl").read_bytes().splitlines():
        try:
            last_metric = int(json.loads(line)["step"])
        except ValueError:
            continue
    last_console = 0
    for match in STEP.finditer((folder / "train.log").read_bytes()):
        # An evaluation immediately after restore establishes the current lineage tip.
        last_console = int(match[1])
    return min(last_metric, last_console)


def counts(values, key):
    return sum(round(x[key] * 16) for x in values)


def summarize(values):
    n = len(values)
    reward = sum(round(v["critic/score/mean"] * 128) for v in values) / (128 * n)
    fail = counts(values, "training/ref_solve_none_ratio")
    success = counts(values, "training/ref_solve_all_ratio")
    mean = lambda key: sum(v[key] for v in values) / n
    drift = [v["actor/weight_drift_rel_l2"] for v in values]
    tokens = sum(v["rollout_corr/policy_tokens"] for v in values)
    return {
        "reward": reward,
        "policy_tokens": int(tokens),
        "k3_mean": mean("rollout_corr/kl_k3"),
        "k3_token_weighted": sum(
            v["rollout_corr/kl_k3"] * v["rollout_corr/policy_tokens"] for v in values
        )
        / tokens,
        "k1_mean": mean("rollout_corr/kl_k1"),
        "token_ess_fraction": mean("rollout_corr/ess_fraction"),
        "group_count": 16 * n,
        "all_failed_groups": fail,
        "all_success_groups": success,
        "zero_advantage_fraction": (fail + success) / (16 * n),
        "updates_with_all_groups_zero_advantage": sum(
            v["zero_group"] == 1 for v in values
        ),
        "updates_with_zero_logged_grad_norm": sum(
            v["actor/grad_norm"] == 0 for v in values
        ),
        "variance_lower": mean("var_lo"),
        "variance_upper": mean("var_hi"),
        "mean_grad_norm": mean("actor/grad_norm"),
        "pg_clip_fraction": mean("actor/pg_clipfrac"),
        "ref_kl": mean("actor/kl_loss"),
        "policy_nll": mean("rollout_corr/rollout_neg_log_prob_mean"),
        "response_length": mean("response_length/mean"),
        "relative_weight_drift_mean": np.mean(drift),
        "relative_weight_drift_sum": sum(drift),
        "relative_weight_movement_upper": np.expm1(np.log1p(drift).sum()),
        "relative_logit_drift_mean": mean("actor/logit_drift_rel_l2"),
    }


def validation(values):
    result = {}
    for key, metric in [
        ("reward", "val-core/test_{}/reward/mean@1"),
        ("legal", "val-aux/test_{}/first_move_legality_score/mean@1"),
        ("correct", "val-aux/test_{}/first_move_score/mean@1"),
    ]:
        hits = [
            round(values[metric.format(t)] * n) for t, n in [("B3", 267), ("B4", 287)]
        ]
        for t, h in zip(("b3", "b4"), hits):
            result[t + "_" + key + "_hits"] = h
        result["b34_" + key] = sum(hits) / 554
    return result


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(refresh, limit):
    if refresh:
        # The active uploader can replace a generation between listing and copying.
        for attempt in range(3):
            try:
                snapshot()
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
    folders = {}
    for prec in ("bf16", "nvfp4"):
        folders[(prec, 0)] = ROOT / "results/stage1_sync_rl" / f"50m_9.2B_{prec}"
        folders[(prec, 2)] = (
            CACHE / "stage2" if prec == "bf16" else SNAPSHOT
        ) / f"50m_{prec}_lag2"
    end = min(terminal_stage(f) for f in folders.values())
    if limit is not None:
        end = min(limit, end)
    end = (end // 50) * 50
    if end < 350:
        raise ValueError(f"Only {end} matched scheduled updates available")
    evidence = {}
    windows = []
    validations = []
    repeats = []
    for (prec, lag), folder in folders.items():
        steps, validate = history(folder, end)
        for step, metrics in steps.items():
            assert int(metrics["actor/learner_version"]) == step - 1
            assert int(metrics["actor/behavior_version"]) == max(0, step - 1 - lag)
        for step in range(0, end + 1, 50):
            validations.append(
                dict(precision=prec, lag=lag, step=step, **validation(validate[step]))
            )
        observations = defaultdict(list)
        for match in STEP.finditer((folder / "train.log").read_bytes()):
            step = int(match[1])
            if step > end or b"val-core/test_B3/reward/mean@1:" not in match[2]:
                continue
            values = {k: float(v) for k, v in FIELD.findall(match[2].decode())}
            observations[step].append(
                dict(
                    precision=prec,
                    lag=lag,
                    step=step,
                    evaluation="scheduled"
                    if "perf/total_num_tokens" in values
                    else "initial_or_restore",
                    **validation(values),
                )
            )
        for records in observations.values():
            if len(records) > 1:
                repeats.extend(records)
        for stop in range(50, end + 1, 50):
            for period, start in [("window", stop - 49), ("cumulative", 1)]:
                window = [steps[i] for i in range(start, stop + 1)]
                windows.append(
                    dict(
                        precision=prec,
                        lag=lag,
                        kind=period,
                        start_step=start,
                        end_step=stop,
                        k3_first_step=window[0]["rollout_corr/kl_k3"],
                        **summarize(window),
                    )
                )
        evidence[f"{prec}_lag{lag}"] = {
            name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in ["metrics.jsonl", "train.log"]
        }
    generations = load_inventory(SNAPSHOT / "snapshot.txt")
    write_csv("lag2_matched_windows.csv", windows)
    write_csv("lag2_matched_validation.csv", validations)
    if repeats:
        write_csv("lag2_matched_repeated_validation.csv", repeats)
    (OUT / "lag2_matched_sources.json").write_text(
        json.dumps(
            {
                "through": end,
                "sha256": evidence,
                "nvfp4_lag2_gcs": generations,
                "b3_puzzles": 267,
                "b4_puzzles": 287,
                "groups_per_step": 16,
                "samples_per_group": 8,
            },
            indent=2,
        )
        + "\n"
    )
    print("Matched four arms through step", end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-cached", action="store_true")
    parser.add_argument("--through", type=int)
    args = parser.parse_args()
    run(not args.use_cached, args.through)
