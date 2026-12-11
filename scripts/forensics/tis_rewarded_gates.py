"""Compare TIS and dual-clip PPO on the same four rewarded W4A4 prompt groups.

The reported gradient applies to the direct FP32 output matrix conditional on
the recorded final hidden states. Token IS is an estimator reference only.
When a puzzle is omitted, its rows are zeroed while the original microbatch
denominators stay fixed. Fractions projected on the TIS-minus-PPO difference
add to one, and can be negative when component updates oppose one another.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from score_centering_estimator import FIXTURE, RESULTS, collect
from stage2_mechanism_clipping import digest


def write_csv(path, records):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def analyze(path, age):
    with np.load(FIXTURE) as fixture, np.load(path) as bundle:
        assert str(bundle["fixture_sha256"]) == digest(FIXTURE)
        expected_hashes = json.loads(str(fixture["checkpoint_sha256"]))
        assert str(bundle["checkpoint_sha256"]) == expected_hashes["350"]
        behavior_version = int(fixture["behavior_version"])
        valid = fixture["valid"]
        row, _ = np.where(valid)
        actions = fixture["ids"][:, -valid.shape[1]:][valid]
        reward = fixture["rewards"].astype(np.float64)
        puzzle_ids = fixture["puzzles"].tolist()
        groups, draws = reward.shape
        assert (groups, draws) == (4, 8)
        p = softmax(bundle["learner"][valid].astype(np.float64), axis=-1)
        q = softmax(bundle["behavior"][valid].astype(np.float64), axis=-1)
        features = bundle["hidden"][valid].astype(np.float64)
        full_ratio = p / q
        token = np.arange(len(actions))
        ratio = full_ratio[token, actions]
        delta_error = np.max(np.abs(np.log(ratio) - fixture[f"dlogp_{age}"][valid]))
        assert delta_error < 2e-5, delta_error

    reward_std = reward.std(1, ddof=1, keepdims=True)
    advantage = (reward - reward.mean(1, keepdims=True)) / (reward_std + 1e-6)
    advantage = advantage.ravel()[row]
    positive = advantage > 0
    negative = advantage < 0
    # Historical loss averaged two token means (one per 16-draw microbatch).
    denominator = np.array([valid[:16].sum(), valid[16:].sum()])[row // 16]
    token_weight = advantage / (2 * denominator)
    scores = -p.copy()
    scores[token, actions] += 1
    ppo_gate = (positive & (ratio <= 1.2)) | (negative & (ratio >= 0.8) & (ratio <= 3))
    ppo = ratio * ppo_gate
    tis = np.minimum(ratio, 2.0)
    tail_probability = (q * (full_ratio > 2)).sum(axis=-1)
    removed_mass = np.maximum(p - 2 * q, 0).sum(axis=-1)

    def gradient(coefficient):
        return ((token_weight * coefficient)[:, None] * scores).T @ features

    norm = np.linalg.norm
    summary = []
    for omit in [None, *range(groups)]:
        keep = np.ones(len(row), dtype=bool) if omit is None else row // draws != omit
        gp = gradient(ppo * keep)
        gt = gradient(tis * keep)
        gi = gradient(ratio * keep)
        diff = gt - gp
        summary.append({
            "behavior_version": behavior_version,
            "learner_age": age,
            "omitted_puzzle": "none" if omit is None else puzzle_ids[omit],
            "valid_tokens": int(keep.sum()),
            "positive_tokens": int((positive & keep).sum()),
            "negative_tokens": int((negative & keep).sum()),
            "sampled_ratio_above_2": int(((ratio > 2) & keep).sum()),
            "mean_q_probability_above_2": tail_probability[keep].mean(),
            "mean_probability_mass_removed_by_cap_2": removed_mass[keep].mean(),
            "tis_minus_ppo_over_ppo_norm": norm(diff) / norm(gp),
            "cos_tis_ppo": np.vdot(gt, gp) / (norm(gt) * norm(gp)),
            "tis_minus_token_is_over_is_norm": norm(gt - gi) / norm(gi),
            "max_sampled_log_ratio_error": delta_error,
        })

    diff = gradient(tis - ppo)
    gates = []
    for rule, affected, eligible in (
        ("positive_above_1.2", positive & (ratio > 1.2), positive),
        ("negative_below_0.8", negative & (ratio < 0.8), negative),
        ("negative_above_2_through_3", negative & (ratio > 2) & (ratio <= 3), negative),
        ("negative_above_3", negative & (ratio > 3), negative),
    ):
        component = gradient((tis - ppo) * affected)
        gates.append({
            "behavior_version": behavior_version,
            "learner_age": age,
            "rule": rule,
            "affected_tokens": int(affected.sum()),
            "eligible_tokens_of_sign": int(eligible.sum()),
            "component_norm_over_difference_norm": norm(component) / norm(diff),
            "projected_share_of_tis_minus_ppo": np.vdot(component, diff) / np.vdot(diff, diff),
        })
    np.testing.assert_allclose(sum(g["projected_share_of_tis_minus_ppo"] for g in gates), 1)
    return summary, gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/forensics_ckpts"))
    parser.add_argument(
        "--bundles", type=Path, default=Path("/tmp"), help="Temporary replay archives"
    )
    parser.add_argument("--out", type=Path, default=RESULTS / "tis_scrutiny")
    args = parser.parse_args()
    args.bundles.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    summary, gates = [], []
    inputs = [
        (0, "score_centering_rewarded_nv348_age0.npz"),
        (2, "score_centering_rewarded_nv348.npz"),
    ]
    for age, filename in inputs:
        path = args.bundles / filename
        if not path.exists():
            collect(args.cache, path, age=age)
        summary_age, gates_age = analyze(path, age)
        summary.extend(summary_age)
        gates.extend(gates_age)
    write_csv(args.out / "rewarded_head.csv", summary)
    write_csv(args.out / "rewarded_gates.csv", gates)


if __name__ == "__main__":
    main()
