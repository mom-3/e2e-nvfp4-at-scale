"""Measure training trajectories for all 16 Stage 2 arms and their four Stage 1 controls.

The compact input comes from results/stage2_async_lag. This script also reads
train.log from each run, either beside metrics.jsonl or in RUN/train.log under
--console-root. The corresponding read-only GCS prefix is
gs://memorylayers/neon-chess-h100-50m/20261209/stage2-async-lag/. The four
control logs have the same layout under the sibling stage1-sync-rl/ prefix.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from curves import FIELD, STEP, variance_bounds
from fetch import ROOT

RESULTS = ROOT / "results"
FIELDS = {
    "k3": "rollout_corr/kl_k3",
    "k1": "rollout_corr/kl_k1",
    "ess_fraction": "rollout_corr/ess_fraction",
    "ess": "rollout_corr/ess",
    "policy_tokens": "rollout_corr/policy_tokens",
    "behavior_nll": "rollout_corr/rollout_neg_log_prob_mean",
    "grad_norm": "actor/grad_norm",
    "weight_drift": "actor/weight_drift_rel_l2",
    "probe_logit_drift": "actor/logit_drift_rel_l2",
    "clipfrac": "actor/pg_clipfrac",
    "clipfrac_lower": "actor/pg_clipfrac_lower",
    "reference_kl": "actor/kl_loss",
    "ppo_kl": "actor/ppo_kl",
    "reward": "critic/score/mean",
    "length": "response_length/mean",
    "cap_fraction": "response_length/clip_ratio",
    "group_reward_var_lower": "var_lo",
    "group_reward_var_upper": "var_hi",
    "zero_advantage_groups": "zero_group",
    "all_failed_groups": "training/ref_solve_none_ratio",
    "all_success_groups": "training/ref_solve_all_ratio",
}


def terminal_history(local, console, end):
    source = local / "metrics.jsonl"
    text = source.read_bytes()
    mirror = console / "metrics.jsonl"
    if mirror.is_file() and mirror.read_bytes() != text:
        raise ValueError(
            f"Console bundle metrics differ from repository for {local.name}"
        )
    compact = {}
    for line in text.splitlines():
        try:
            row = json.loads(line.lstrip(b"\0"))
        except (ValueError, UnicodeError):
            # The Stage 1 20M NV compact file has an unreadable abandoned record.
            continue
        step = row.pop("step")
        if compact and step <= next(reversed(compact)):
            compact = {k: v for k, v in compact.items() if k < step}
        compact[step] = row

    steps, validations = {}, {}
    for match in STEP.finditer((console / "train.log").read_bytes()):
        step = int(match[1])
        record = {
            k: float(v) for k, v in FIELD.findall(match[2].decode(errors="replace"))
        }
        if "training/global_step" not in record:
            if step == 0:
                steps.clear()
                validations.clear()
            else:
                # Scheduled evaluations precede the repeated restore-time draw.
                steps = {k: v for k, v in steps.items() if k <= step}
                validations = {k: v for k, v in validations.items() if k <= step}
                continue
        elif step <= end:
            if step != len(steps) + 1:
                raise ValueError(
                    f"{local.name} discontinuous console lineage at {step}"
                )
            steps[step] = record
        if step <= end and step % 50 == 0:
            validations[step] = {
                k: v for k, v in record.items() if k.startswith("val-")
            }
    expected = set(range(1, end + 1))
    if set(steps) != expected or not expected <= compact.keys():
        raise ValueError(f"{local.name} lacks required training steps")
    for step, record in steps.items():
        full = compact[step]
        for key, value in full.items():
            if key not in record or abs(record[key] - value) > 0.000501:
                raise ValueError(
                    f"{local.name} console vs JSON mismatch at {step=} {key=}"
                )
        record.update(full)
        failed, perfect = [
            round(record["training/ref_solve_" + x + "_ratio"] * 16)
            for x in ("none", "all")
        ]
        wins = round(record["critic/score/mean"] * 128)
        record["zero_group"] = (failed + perfect) / 16
        record["var_lo"], record["var_hi"] = variance_bounds(
            16 - failed - perfect, wins - 8 * perfect
        )
    return steps, validations


def collect_run(local, console, size, precision, lag, initial_norm):
    end = json.loads((local / "full_eval.json").read_text())["checkpoint_step"]
    steps, validations = terminal_history(local, console, end)
    df = pd.DataFrame.from_dict(steps, orient="index").rename_axis("step")
    assert np.array_equal(df["actor/learner_version"], df.index - 1)
    assert np.array_equal(
        df["actor/behavior_version"], np.maximum(0, df.index - 1 - lag)
    )
    data = df[list(FIELDS.values())].rename(columns={v: k for k, v in FIELDS.items()})
    for key in ["all_failed_groups", "all_success_groups"]:
        data[key] = (16 * data[key]).round() / 16
    data["reward"] = (128 * data.reward).round() / 128
    data["abs_weight_step_approx"] = initial_norm * data.weight_drift
    # Triangle inequality on every saved relative step brackets its pre-update norm.
    data["abs_weight_step_lo"] = data.abs_weight_step_approx * (
        1 - data.weight_drift
    ).cumprod().shift(1, fill_value=1)
    data["abs_weight_step_hi"] = data.abs_weight_step_approx * (
        1 + data.weight_drift
    ).cumprod().shift(1, fill_value=1)
    data["zero_grad"] = data.grad_norm == 0
    data["all_groups_constant"] = data.zero_advantage_groups == 1
    data["train_pass8"] = 1 - data.all_failed_groups
    # Sum of conditional token discrepancies per sampled trajectory (16 groups of 8).
    for k in ("k1", "k3"):
        data[f"mean_{k}_sum_per_trajectory"] = data[k] * data.policy_tokens / 128
    rows = []
    ranges = [
        ("all", 1, end),
        ("after_warmup", lag + 1, end),
        ("last100", end - 99, end),
    ]
    ranges += [
        ("first_ramp", a, b) for a, b in [(1, 1), (2, 8), (9, 16), (17, 32), (33, 65)]
    ]
    ranges += [("hundred", n + 1, n + 100) for n in range(0, end, 100)]
    for period, start, stop in ranges:
        sub = data.loc[start:stop]
        row = dict(period=period, start=start, end=stop, **sub.mean().to_dict())
        row["train_wins_per_covered_group"] = (
            8 * row["reward"] / row["train_pass8"] if row["train_pass8"] else np.nan
        )
        row["k3_token_weighted"] = np.average(sub.k3, weights=sub.policy_tokens)
        row["nll_token_weighted"] = np.average(
            sub.behavior_nll, weights=sub.policy_tokens
        )
        row["k3_median"] = sub.k3.median()
        row["k3_q95"] = sub.k3.quantile(0.95)
        row["tokens_total"] = int(sub.policy_tokens.sum())
        rows.append(dict(size=size, precision=precision, lag=lag, **row))
    val = []
    for index, metrics in validations.items():
        row = {"size": size, "precision": precision, "lag": lag, "step": index}
        for suffix, field in (
            ("reward", "val-core/test_{}/reward/mean@1"),
            ("first_correct", "val-aux/test_{}/first_move_score/mean@1"),
            ("legal", "val-aux/test_{}/first_move_legality_score/mean@1"),
        ):
            row[suffix] = (
                sum(
                    round(n * metrics[field.format(tier)])
                    for tier, n in (("B3", 267), ("B4", 287))
                )
                / 554
            )
        val.append(row)
    scalars = (
        df.agg(["count", "mean", "min", "max"]).T.rename_axis("metric").reset_index()
    )
    scalars["size"] = size
    scalars["precision"] = precision
    scalars["lag"] = lag
    return rows, val, scalars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--console-root", type=Path, default=RESULTS / "stage2_async_lag"
    )
    parser.add_argument(
        "--stage1-console-root", type=Path, default=RESULTS / "stage1_sync_rl"
    )
    parser.add_argument("--out", type=Path, default=RESULTS / "forensics/stage2_lag")
    args = parser.parse_args()
    norms = (
        pd.read_csv(RESULTS / "forensics/drift_bounds.csv")
        .set_index("name")
        .initial_norm
    )
    runs = []
    for arm in sorted((RESULTS / "stage2_async_lag").iterdir()):
        size, precision, lagtext = arm.name.split("_")
        sft = f"{size}_{'11B' if size == '20m' else '9.2B'}_{'bf16' if precision == 'mismatch' else precision}"
        console = arm if (arm / "train.log").exists() else args.console_root / arm.name
        runs.append(
            (
                arm,
                console,
                size,
                precision,
                int(lagtext.removeprefix("lag")),
                norms[sft],
            )
        )
    for size, budget in (("20m", "11B"), ("50m", "9.2B")):
        for precision in ("bf16", "nvfp4"):
            arm = RESULTS / f"stage1_sync_rl/{size}_{budget}_{precision}"
            console = (
                arm
                if (arm / "train.log").exists()
                else args.stage1_console_root / arm.name
            )
            runs.append((arm, console, size, precision, 0, norms[arm.name]))
    records, validations, all_scalars = [], [], []
    for params in runs:
        rows, val, scalars = collect_run(*params)
        all_scalars.append(scalars)
        records.extend(rows)
        validations.extend(val)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).sort_values(
        ["size", "precision", "lag", "period", "start"]
    ).to_csv(args.out / "training_signals.csv", index=False)
    pd.concat(all_scalars, ignore_index=True).sort_values(
        ["size", "precision", "lag", "metric"]
    ).to_csv(args.out / "training_scalar_summary.csv", index=False)
    pd.DataFrame(validations).sort_values(["size", "precision", "lag", "step"]).to_csv(
        args.out / "online_signals.csv", index=False
    )


if __name__ == "__main__":
    main()
