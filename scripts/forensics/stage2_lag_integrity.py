"""Audit Stage 2 lag versions, raw-record lineage, evaluation provenance and SFT warmup.

Use --console-root DIRECTORY to check every selected JSONL scalar against train.log (the
console prints three decimals). The four committed result files suffice for the
remaining checks. By default, outputs go in results/forensics/stage2_lag.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

import yaml

ROOT = Path(__file__).resolve().parents[2]
STEP = re.compile(rb"\bstep:(\d+) - ([^\r\n]+)")
FIELD = re.compile(r"(?:^| - )([^: ]+):([-+.\deE]+)")
BASE_FIELDS = {
    "actor/" + k
    for k in (
        "policy_lag",
        "learner_version",
        "behavior_version",
        "grad_norm",
        "weight_drift_rel_l2",
        "logit_drift_rel_l2",
    )
} | {
    "rollout_corr/" + k
    for k in (
        "kl_k1",
        "kl_k3",
        "ess",
        "ess_fraction",
        "policy_tokens",
        "rollout_neg_log_prob_mean",
    )
}
TIERS = {"B1": 310, "B2": 299, "B3": 267, "B4": 288, "B5": 320}


def leaves(value, path=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from leaves(child, f"{path}.{key}" if path else key)
    else:
        yield path, value


def check_log(folder, rows, end):
    raw = (folder / "train.log").read_bytes()
    final = {}
    restore_evals = []
    extra_zero_starts = 0
    for match in STEP.finditer(raw):
        step = int(match[1])
        printed = dict(FIELD.findall(match[2].decode()))
        if "perf/total_num_tokens" not in printed:
            if final and step == 0:
                extra_zero_starts += 1
            if step:
                restore_evals.append(step)
            final = {i: data for i, data in final.items() if i <= step}
        elif step <= end:
            assert step == len(final) + 1, (folder, step)
            final[step] = printed
    assert set(final) == set(rows)
    checks = 0
    for i, row in rows.items():
        for key in row.keys() - {"step"}:
            assert abs(float(final[i][key]) - row[key]) <= 0.000500001, (folder, i, key)
            checks += 1
    return {
        "rounded_scalar_comparisons": checks,
        "restored_at": restore_evals,
        "restarted_from_zero": extra_zero_starts,
        "missing_dataloader_warnings": raw.count(b"No dataloader state found"),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def audit_run(folder, logs):
    get = lambda name: json.loads((folder / name).read_text())
    config = dict(leaves(yaml.safe_load((folder / "config.yaml").read_bytes())))
    completed, evaluation = get("complete.json"), get("full_eval.json")
    name = folder.name
    size, arm, lag_tag = name.split("_")
    lag = int(lag_tag.removeprefix("lag"))
    end = 800 if size == "20m" else 600
    learner = "bf16" if arm == "mismatch" else arm
    behavior = "nvfp4" if arm == "mismatch" else learner
    assert completed["run"] == name
    assert (
        config["actor_rollout_ref.model.forward_precision"]
        == learner
        == completed["precision"]
        == evaluation["precision"]
    )
    assert (
        config["actor_rollout_ref.rollout.forward_precision"] or learner
    ) == behavior
    override = completed["rollout_precision"]
    assert (learner if override in (None, "null") else override) == behavior
    assert evaluation.get("rollout_precision", behavior) == behavior
    assert (
        end
        == config["trainer.total_training_steps"]
        == completed["steps"]
        == evaluation["checkpoint_step"]
    )
    assert (
        lag
        == config["actor_rollout_ref.rollout.policy_lag"]
        == completed["lag"]
        == evaluation["lag"]
    )
    assert (
        evaluation["seed"]
        == config["data.seed"]
        == config["actor_rollout_ref.rollout.seed"]
        == 42
    )
    assert evaluation["samples_per_puzzle"] == 8
    for tier, count in TIERS.items():
        assert (
            evaluation["benchmark"][tier]["puzzles"]
            == evaluation["metrics"][f"val-chess/{tier}/puzzles"]
            == count
        )
    for k, draws in ((1, 8), (8, 1)):
        counts = [
            evaluation["metrics"][f"val-chess/{tier}/pass@{k}"] * count * draws
            for tier, count in TIERS.items()
        ]
        assert all(abs(v - round(v)) < 1e-8 for v in counts)
        overall = evaluation["metrics"][f"val-chess/overall/pass@{k}"]
        assert abs(sum(counts) - overall * draws * sum(TIERS.values())) < 1e-8
    rows, counts, fingerprints = {}, Counter(), {}
    raw_rows, padded, resets, extra = 0, [], [], []
    previous = 0
    for no, line in enumerate((folder / "metrics.jsonl").read_bytes().splitlines(), 1):
        clean = line.lstrip(b"\0")
        r = json.loads(clean)
        s = r["step"]
        if len(clean) != len(line):
            padded.append({"line": no, "step": s, "nul_bytes": len(line) - len(clean)})
        if s <= previous:
            resets.append([previous, s])
        previous = s
        raw_rows += 1
        assert BASE_FIELDS <= r.keys() and all(math.isfinite(v) for v in r.values())
        assert r["actor/learner_version"] == s - 1
        assert r["actor/behavior_version"] == max(0, s - 1 - lag)
        assert r["actor/policy_lag"] == min(s - 1, lag)
        assert (
            r["actor/learner_version"] - r["actor/behavior_version"]
            == r["actor/policy_lag"]
        )
        assert r["rollout_corr/kl_k3"] >= 0
        assert 0 <= r["rollout_corr/ess_fraction"] <= 1 + 1e-10
        assert math.isclose(
            r["rollout_corr/ess"] / r["rollout_corr/policy_tokens"],
            r["rollout_corr/ess_fraction"],
            abs_tol=1e-12,
        )
        counts[s] += 1
        fingerprints.setdefault(s, set()).add(tuple(sorted(r.items())))
        if s > end:
            extra.append(s)
        else:
            rows[s] = r
    assert set(rows) == set(range(1, end + 1))
    scheduled = [r for r in rows.values() if any(k.startswith("val-chess/") for k in r)]
    assert len(scheduled) == end // 50
    for r in scheduled:
        assert r["step"] % 50 == 0
        assert {k: v for k, v in r.items() if k.startswith("val-chess/")} == {
            f"val-chess/{tier}/puzzles": 0 for tier in ("overall", *TIERS)
        }
    stats = {
        "run": name,
        "steps": end,
        "configured_lag": lag,
        "learner_precision": learner,
        "behavior_precision": behavior,
        "version_errors": 0,
        "raw_rows": raw_rows,
        "duplicates": sum(v - 1 for v in counts.values()),
        "conflicting_steps": sum(len(v) > 1 for v in fingerprints.values()),
        "overwritten_ranges": resets,
        "beyond_endpoint": extra,
        "nul_prefixed_rows": padded,
        "ramp_steps": lag,
        "full_lag_steps": end - lag,
        "scheduled_empty_val_tiers": len(scheduled),
        "eval_batch_size": evaluation.get("batch_size"),
        "eval_rollout_precision": evaluation.get("rollout_precision"),
    }
    console = None
    if logs:
        copy = logs / name
        for fn in ("full_eval.json", "complete.json", "config.yaml", "metrics.jsonl"):
            assert (copy / fn).read_bytes() == (folder / fn).read_bytes(), (folder, fn)
        console = check_log(copy, rows, end)
    return rows, config, stats, console


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=ROOT / "results/stage2_async_lag")
    ap.add_argument(
        "--console-root",
        type=Path,
        help="optional complete run directories containing train.log",
    )
    ap.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/forensics/stage2_lag"
    )
    args = ap.parse_args()
    runs, configs, receipts, consoles, manifest = {}, {}, [], {}, {}
    for folder in sorted(args.runs.glob("*_lag*")):
        rows, config, receipt, console = audit_run(folder, args.console_root)
        if console is not None:
            consoles[folder.name] = console
        manifest[folder.name] = {
            n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
            for n in ("metrics.jsonl", "config.yaml", "complete.json", "full_eval.json")
        }
        runs[folder.name] = rows
        configs[folder.name] = config
        receipts.append(receipt)
    assert len(runs) == 16
    all_paths = set.union(*(set(c) for c in configs.values()))
    varying = sorted(
        k
        for k in all_paths
        if len({json.dumps(c.get(k), sort_keys=True) for c in configs.values()}) > 1
    )
    assert set(varying) == {
        "actor_rollout_ref.model.forward_precision",
        "actor_rollout_ref.rollout.forward_precision",
        "actor_rollout_ref.rollout.policy_lag",
        "trainer.total_training_steps",
    }

    def first_difference(left, right, key):
        return next((s for s in sorted(left) if left[s][key] != right[s][key]), None)

    pairs = []
    for arm in ("bf16", "nvfp4", "mismatch"):
        names = sorted(n for n in runs if n.startswith("50m_" + arm + "_"))
        for a, b in combinations(names, 2):
            first_version_change = min(int(k.split("lag")[-1]) for k in (a, b)) + 2

            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "predicted_first_different_version": first_version_change,
                    "first_different_nll": first_difference(
                        runs[a], runs[b], "rollout_corr/rollout_neg_log_prob_mean"
                    ),
                    "first_different_token_count": first_difference(
                        runs[a], runs[b], "rollout_corr/policy_tokens"
                    ),
                }
            )
    warmup = []
    for arm in ("bf16", "nvfp4"):
        rows = runs[f"50m_{arm}_lag64"]
        for lo, hi in ((0, 0), (1, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 64)):
            batch = [rows[i + 1] for i in range(lo, hi + 1)]
            assert all(r["actor/behavior_version"] == 0 for r in batch)
            warmup.append(
                {
                    "precision": arm,
                    "age_min": lo,
                    "age_max": hi,
                    "mean_k3": mean(r["rollout_corr/kl_k3"] for r in batch),
                    "mean_ess_fraction": mean(
                        r["rollout_corr/ess_fraction"] for r in batch
                    ),
                }
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def write_json(name, data):
        (args.output_dir / name).write_text(json.dumps(data, indent=2) + "\n")

    with (args.output_dir / "integrity.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(receipts[0]), lineterminator="\n"
        )
        writer.writeheader()
        for row in receipts:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()}
            )
    write_json(
        "integrity_details.json",
        {
            "input_sha256": manifest,
            "varying_config_leaves": varying,
            "behavior_prefix_pairs": pairs,
            "frozen_sft_warmup": warmup,
        },
    )
    if consoles:
        write_json("console_integrity.json", consoles)
    print(
        "Verified",
        sum(r["steps"] for r in receipts),
        "updates across",
        len(receipts),
        "runs.",
    )


if __name__ == "__main__":
    main()
