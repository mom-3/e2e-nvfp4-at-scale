"""Recover scheduled validation on the final checkpoint lineage from the local Stage 1 logs."""

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = RESULTS / "pavel_repro"
STEP = re.compile(rb"\bstep:(\d+) - ([^\r\n]+)")
FIELD = re.compile(r"(?:^| - )([^: ]+):([-+.\deE]+)")
COUNTS = {"B3": 267, "B4": 287}  # online, after prompt filtering
TIERS = ("B1", "B2", "B3", "B4", "B5")


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract(folder, precision):
    name = folder.name
    fe = read(folder / "full_eval.json")
    end = fe["checkpoint_step"]
    assert fe["lag"] == 0 and fe["precision"] == precision and fe["samples_per_puzzle"] == 8
    receipt = (folder / "complete.json").read_bytes()
    try:
        complete = json.loads(receipt)
        assert (name, precision, end) == (complete["run"], complete["precision"], complete["steps"])
        receipt_ok = True
    except ValueError:
        if (name, receipt) != ("20m_11B_bf16", b"run:20m_11B_bf16n"):
            raise
        receipt_ok = False

    metrics = {}
    bad_lines = []
    valid = 0
    for lineno, line in enumerate((folder / "metrics.jsonl").read_bytes().splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError:
            bad_lines.append(lineno)
            continue
        valid += 1
        step = row["step"]
        assert row["actor/policy_lag"] == 0
        assert row["actor/behavior_version"] == row["actor/learner_version"] == step - 1
        metrics[step] = row
    assert set(range(1, end + 1)) <= metrics.keys()
    # A corrupt abandoned record is acceptable only with complete independently matched final rows.
    raw = (folder / "train.log").read_bytes()
    assert b"filter dataset len: 554" in raw and b"'train_batch_size': 16" in raw
    steps, evals = {}, {}
    resumes = []
    for match in STEP.finditer(raw):
        s = int(match[1])
        v = dict((k, float(val)) for k, val in FIELD.findall(match[2].decode()))
        if "perf/total_num_tokens" not in v:
            # Resuming prints a fresh stochastic evaluation at the last saved step.
            # Retain the scheduled observation and discard the abandoned suffix.
            if s == 0:
                steps.clear()
                evals.clear()
            else:
                resumes.append(s)
                steps = {k: val for k, val in steps.items() if k <= s}
                evals = {k: val for k, val in evals.items() if k <= s}
                continue
        elif s <= end:
            assert s == len(steps) + 1, (name, s)
            n = v["perf/total_num_tokens"]
            assert n == int(n) == v["global_seqlen/mean"]
            assert abs(n / 128 - v["prompt_length/mean"] - v["response_length/mean"]) <= 0.0011
            steps[s] = (
                int(n),
                v["rollout_corr/policy_tokens"],
                v["response_length/mean"],
                v["rollout_corr/rollout_neg_log_prob_mean"],
                v["critic/score/mean"],
            )
        else:
            continue
        if s % 50 == 0:
            successes = []
            for tier, count in COUNTS.items():
                mean = v[f"val-core/test_{tier}/reward/mean@1"]
                assert mean == v[f"val-aux/test_{tier}/outcome_score/mean@1"]
                hits = round(mean * count)
                assert abs(hits / count - mean) <= 0.000500001, (name, s, tier, mean)
                successes.append(hits)
            evals[s] = successes
    assert set(steps) == set(range(1, end + 1))
    assert set(evals) == set(range(0, end + 1, 50))
    for s, (_, policy_tokens, _, _, _) in steps.items():
        assert metrics[s]["rollout_corr/policy_tokens"] == policy_tokens, (name, s)
    assert [fe["benchmark"][t]["puzzles"] for t in TIERS] == [310, 299, 267, 288, 320]
    for k in (1, 8):
        weighted = sum(
            fe["benchmark"][t]["puzzles"] * fe["metrics"][f"val-chess/{t}/pass@{k}"] for t in TIERS
        )
        assert abs(weighted / 1484 - fe["metrics"][f"val-chess/overall/pass@{k}"]) < 1e-10
    points = []
    tokens = 0
    for s, (b3, b4) in sorted(evals.items()):
        interval = [steps[i] for i in range(s - 49, s + 1)] if s else []
        tokens += sum(r[0] for r in interval)
        points.append(
            dict(
                name=name,
                step=s,
                rollout_tokens=tokens,
                B3_hits=b3,
                B4_hits=b4,
                response_tokens_50step_mean=sum(r[2] for r in interval) / 50 if s else "",
                rollout_nll_50step_mean=sum(r[3] for r in interval) / 50 if s else "",
                train_reward_50step_mean=sum(r[4] for r in interval) / 50 if s else "",
            )
        )
    audit = dict(
        name=name,
        terminal_step=end,
        receipt_valid=receipt_ok,
        metrics_repeated=valid - len(metrics),
        malformed_metrics_lines=bad_lines,
        extra_steps=sorted(k for k in metrics if k > end),
        resume_validations=resumes,
        train_log_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return points, audit


def main():
    manifest = read(RESULTS / "sft_manifest_18.json")["checkpoints"]
    folders = RESULTS / "stage1_sync_rl"
    assert {r["name"] for r in manifest} == {p.name for p in folders.iterdir() if p.is_dir()}
    points, audits = [], []
    for ckpt in manifest:
        rows, audit = extract(folders / ckpt["name"], ckpt["precision"])
        points.extend(rows)
        audits.append(audit)
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "validation.csv", points)
    (OUT / "extraction.json").write_text(json.dumps(audits, indent=2) + "\n")


if __name__ == "__main__":
    main()
