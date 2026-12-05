"""Check sweep metrics and align their local history with the latest checkpoint."""

import argparse
import json
import math
from pathlib import Path


TIERS = ("overall", "B1", "B2", "B3", "B4", "B5")
REQUIRED = {
    "rollout_corr/kl_k1", "rollout_corr/ess", "rollout_corr/ess_fraction",
    "actor/weight_drift_rel_l2", "actor/logit_drift_rel_l2", "actor/grad_norm",
    "actor/learner_version", "actor/behavior_version", "actor/policy_lag",
} | {f"val-chess/{tier}/pass@{k}" for tier in TIERS for k in (1, 8)}


def validate_rows(rows, lag):
    for step, row in enumerate(rows, 1):
        missing = REQUIRED - row.keys()
        if row["step"] != step or missing or any(not math.isfinite(row[key]) for key in REQUIRED):
            raise ValueError(f"Invalid metrics at step {step}, missing {sorted(missing)}")
        learner = step - 1
        behavior = max(0, learner - lag)
        if (row["actor/learner_version"], row["actor/behavior_version"], row["actor/policy_lag"]) != (
            learner, behavior, learner - behavior
        ):
            raise ValueError(f"Incorrect behavior version at step {step}")


def write_atomic(path, text):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["resume", "complete"])
    parser.add_argument("run", type=Path)
    parser.add_argument("lag", type=int)
    parser.add_argument("steps", type=int, nargs="?")
    args = parser.parse_args()

    metrics = args.run / "metrics.jsonl"
    marker = args.run / "latest_checkpointed_iteration.txt"
    lines = metrics.read_text().splitlines(keepends=True) if metrics.exists() else []
    if args.action == "resume":
        committed = int(marker.read_text()) if marker.exists() else 0
        # Save precedes logging in the trainer. If a Spot stop interrupted that step,
        # fall back to the newest checkpoint with a complete metrics prefix.
        while committed and (len(lines) < committed or not lines[committed - 1].endswith("\n")):
            earlier = [
                int(path.name.removeprefix("global_step_"))
                for path in args.run.glob("global_step_*")
                if int(path.name.removeprefix("global_step_")) < committed
            ]
            committed = max(earlier, default=0)
        if marker.exists():
            if committed:
                write_atomic(marker, str(committed))
            else:
                marker.unlink()
        lines = lines[:committed]
        validate_rows([json.loads(line) for line in lines], args.lag)
        write_atomic(metrics, "".join(lines))
    else:
        rows = [json.loads(line) for line in lines]
        validate_rows(rows, args.lag)
        if len(rows) != args.steps:
            raise ValueError(f"Expected {args.steps} rows, found {len(rows)}")
        write_atomic(args.run / "complete.json", json.dumps({"steps": args.steps, "seed": 42, "lag": args.lag}) + "\n")


if __name__ == "__main__":
    main()
