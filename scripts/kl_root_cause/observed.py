"""Relate the logged pre-update k3 to the audited within-run RL slope, one row per run.

Offline, Python 3.10+, standard library. Run from any directory.
"""

import argparse
import csv
import itertools
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def archive_metrics(path, end):
    """Keep the last valid diagnostic per committed step after spot resumes."""
    history = {}
    malformed = []
    for line_no, line in enumerate(path.read_bytes().splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError:
            malformed.append(line_no)
            continue
        step = int(row["step"])
        if 1 <= step <= end:
            assert row["actor/policy_lag"] == 0
            assert row["actor/learner_version"] == row["actor/behavior_version"] == step - 1
            assert row["rollout_corr/policy_tokens"] > 0
            history[step] = row
    assert sorted(history) == list(range(1, end + 1)), path
    return [history[step] for step in sorted(history)], malformed


def average_ranks(values):
    groups = defaultdict(list)
    for rank, (idx, value) in enumerate(sorted(enumerate(values), key=lambda x: x[1]), 1):
        groups[value].append((idx, rank))
    ranks = [0.0] * len(values)
    for members in groups.values():
        mean = st.mean(rank for _, rank in members)
        for idx, _ in members:
            ranks[idx] = mean
    return ranks


def association(rows, key):
    rows = sorted(rows, key=lambda r: r["size"])
    x = [math.log10(r[key]) for r in rows]
    y = [r["slope_pp_per_rl_decade"] for r in rows]
    # Remove the size means, then exchange the three slopes within each size.
    centered_x, centered_y, possible = [], [], []
    start = 0
    for _, group in itertools.groupby(rows, key=lambda r: r["size"]):
        stop = start + len(list(group))
        a, b = x[start:stop], y[start:stop]
        centered_x.extend(v - st.mean(a) for v in a)
        residuals = [v - st.mean(b) for v in b]
        centered_y.extend(residuals)
        possible.append(list(itertools.permutations(residuals)))
        start = stop
    obs = st.correlation(centered_x, centered_y)
    null = [
        st.correlation(centered_x, list(itertools.chain.from_iterable(draw)))
        for draw in itertools.product(*possible)
    ]
    print(
        f"{rows[0]['precision']} {key}, log-Pearson={st.correlation(x, y):.4f}, "
        f"Spearman={st.correlation(average_ranks(x), average_ranks(y)):.4f}, "
        f"size-adjusted log-Pearson={obs:.4f}, within-size permutation "
        f"p={sum(abs(r) >= abs(obs) - 1e-12 for r in null)}/{len(null)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/kl_root_cause/observed.csv")
    args = parser.parse_args()
    fits = list(csv.DictReader((ROOT / "results/pavel_repro/run_fits.csv").read_text().splitlines()))
    receipts = {
        r["name"]: r for r in json.loads((ROOT / "results/pavel_repro/extraction.json").read_text())
    }
    rows = []
    for fit in fits:
        name, end = fit["name"], int(fit["steps"])
        data, bad = archive_metrics(ROOT / "results/stage1_sync_rl" / name / "metrics.jsonl", end)
        assert bad == receipts[name]["malformed_metrics_lines"]
        k3 = [r["rollout_corr/kl_k3"] for r in data]
        rows.append(
            dict(
                name=name,
                precision=fit["precision"],
                size=fit["size"],
                tokens=float(fit["T"]),
                steps=end,
                k3_first=k3[0],
                k3_median=st.median(k3),
                k3_first50_median=st.median(k3[:50]),
                k3_last50_median=st.median(k3[-50:]),
                k1_median=st.median(r["rollout_corr/kl_k1"] for r in data),
                ess_fraction_median=st.median(r["rollout_corr/ess_fraction"] for r in data),
                relative_weight_step_median=st.median(r["actor/weight_drift_rel_l2"] for r in data),
                relative_probe_logit_step_median=st.median(r["actor/logit_drift_rel_l2"] for r in data),
                grad_norm_median=st.median(r["actor/grad_norm"] for r in data),
                slope_pp_per_rl_decade=100 * float(fit["B"]),
            )
        )
    assert len(rows) == 18 and sum(r["steps"] for r in rows) == 14_400
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for p in ["bf16", "nvfp4"]:
        rs = [r for r in rows if r["precision"] == p]
        for key in ["k3_first", "k3_median"]:
            vals = [r[key] for r in rs]
            print(f"{p} {key} range {min(vals):.8g} to {max(vals):.8g}, median {st.median(vals):.8g}")
            association(rs, key)


if __name__ == "__main__":
    main()
