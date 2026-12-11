"""Enumerate exact ratio-loss bias and single-group noise on the historical two-token fixture.

The correct first action reaches the second state. All other actions terminate.
Only the correct pair wins. Groups contain eight independent trajectories from one
puzzle, with binary rewards, sample-standardized advantages, and equal trajectory
weight. Each puzzle and visited state has independent learner logits.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import binom

from score_centering_two_token import CONTEXTS, OUT, focal_adv, updates
from stage2_lag_replay import ROOT, SCORES, distributions


def cases(contexts):
    def load(name, step):
        folder = SCORES / name
        # The SFT exports use the shared context order and omit their own manifest.
        if step == "t":
            assert json.loads((folder / "contexts.json").read_text()) == contexts
        return distributions(folder, step)

    bf = load("50m_bf16_lag2_sft_bf16", "sft")
    nv = load("50m_nvfp4_lag2_sft_nvfp4", "sft")
    earlier = load("50m_nvfp4_lag2_350_nvfp4", "t")
    later = load("50m_nvfp4_lag2_400_nvfp4", "t")
    with np.load(OUT / "mismatch_sft_cached.npz") as data:
        mismatch = data["logp"].astype(float)
    mismatch -= logsumexp(mismatch, axis=-1, keepdims=True)
    return {
        "BF16 SFT": (bf["full"], bf["cached"]),
        "NVFP4 SFT": (nv["full"], nv["cached"]),
        "Mismatch SFT": (bf["full"], mismatch),
        "NVFP4 350 to 400": (later["full"], earlier["cached"]),
    }


def token_scores(p, q):
    score = np.eye(p.shape[-1])[None, :, :] - p[:, None, :]
    ratio = p / q

    def centered(vectors):
        return vectors - (q[:, :, None] * vectors).sum(1, keepdims=True)

    yield "PG", score, score
    yield "SC", centered(score), centered(score)
    weighted = score * ratio[:, :, None]
    yield "IS", weighted, weighted
    for cap in [0.8, 1, 1.1, 1.2, 1.5, 2, 3, 5, 10, 100]:
        weighted = score * np.minimum(ratio, cap)[:, :, None]
        yield f"TIS cap {cap:g}", weighted, weighted
        if cap == 2:
            yield "TIS cap 2 + SC", centered(weighted), centered(weighted)

    # The eight subsets include untruncated IS (no gates) and production PPO
    # (all three gates). The negative-advantage upper gate comes from dual clip.
    gates = ("pos_upper", "neg_lower", "neg_upper_dual")
    for n in range(1, 4):
        for chosen in itertools.combinations(gates, n):
            positive = ratio * (ratio <= 1.2) if "pos_upper" in chosen else ratio
            negative = ratio * (ratio >= 0.8) if "neg_lower" in chosen else ratio
            if "neg_upper_dual" in chosen:
                negative = negative * (ratio <= 3.0)
            label = "PPO" if n == 3 else "IS gates " + " + ".join(chosen)
            yield label, score * positive[:, :, None], score * negative[:, :, None]


def paths(q, targets, positive, negative):
    """Return winning score, failure scores, and unconditional outcome probabilities."""
    vocab = q.shape[-1]
    a, b = targets
    wrong_a = np.arange(vocab) != a
    wrong_b = np.arange(vocab) != b
    winner = np.concatenate([positive[0, a], positive[1, b]])
    first_miss = np.column_stack([negative[0, wrong_a], np.zeros((vocab - 1, vocab))])
    second_miss = np.column_stack(
        [np.repeat(negative[0, a, None], vocab - 1, axis=0), negative[1, wrong_b]]
    )
    win_prob = q[0, a] * q[1, b]
    fail_prob = np.r_[q[0, wrong_a], q[0, a] * q[1, wrong_b]]
    np.testing.assert_allclose(win_prob + fail_prob.sum(), 1.0, atol=1e-12)
    return winner, np.vstack([first_miss, second_miss]), win_prob, fail_prob


def group_moments(winner, failures, win_prob, fail_prob):
    """Condition on G's win count to include the dependence of the eight advantages."""
    conditional = fail_prob / (1 - win_prob)
    mean_failure = conditional @ failures
    failure_variance = conditional @ ((failures - mean_failure) ** 2).sum(1)
    counts = np.arange(9)
    count_prob = binom.pmf(counts, 8, win_prob)
    fraction = counts / 8
    sd = np.sqrt(8 / 7 * fraction * (1 - fraction)) + 1e-6
    means = (fraction * (1 - fraction) / sd)[:, None] * (winner - mean_failure)
    expected = count_prob @ means
    variance_trace = count_prob @ (
        ((means - expected) ** 2).sum(1)
        + ((8 - counts) / 64) * (fraction / sd) ** 2 * failure_variance
    )
    return expected, variance_trace


def peer_controls(p, q, targets, oracle):
    """Change the focal trajectory law and the seven peers' reward law separately.

    Full-path IS integrates focal scores under p. Peer calibration integrates the
    focal advantage under seven p-sampled peers, conditioning on the focal reward.
    """
    methods = {
        method: (positive, negative)
        for method, positive, negative in token_scores(p, q)
        if method in {"PG", "IS"}
    }
    for path_is in [False, True]:
        law = p if path_is else q
        scores = methods["PG" if path_is else "IS"]
        win, fail, win_prob, fail_prob = paths(law, targets, *scores)
        for calibrate_peers in [False, True]:
            peer_law = p if calibrate_peers else q
            peer_win = np.prod(peer_law[np.arange(2), targets])
            gradient = (
                focal_adv(peer_win, 1) * win_prob * win
                + focal_adv(peer_win, 0) * (fail_prob @ fail)
            )
            if path_is and calibrate_peers:
                np.testing.assert_allclose(gradient, oracle, atol=1e-12)
            yield path_is, calibrate_peers, ((gradient - oracle) ** 2).sum()


def run(out):
    contexts = json.loads(CONTEXTS.read_text())
    details, controls = [], []
    for case, (learner, sampler) in cases(contexts).items():
        for i, row in enumerate(contexts):
            targets = (row["input_ids"][-1], row["target"])
            p = np.exp(learner[i, -2:])
            q = np.exp(sampler[i, -2:])
            oracle = updates(p, p, targets)["PG"].ravel()
            norm_sq = oracle @ oracle
            for method, positive, negative in token_scores(p, q):
                gradient, variance = group_moments(*paths(q, targets, positive, negative))
                bias_sq = ((gradient - oracle) ** 2).sum()
                details.append((case, row["puzzle"], method, norm_sq, bias_sq, variance))
            for path_is, peer_fix, err in peer_controls(p, q, targets, oracle):
                controls.append((case, path_is, peer_fix, norm_sq, err))
    columns = ["case", "puzzle", "method", "oracle_norm_sq", "bias_sq", "variance_trace"]
    puzzles = pd.DataFrame(details, columns=columns)
    sums = puzzles.groupby(["case", "method"])[columns[3:]].sum()
    summary = pd.DataFrame({
        "relative_bias": np.sqrt(sums.bias_sq / sums.oracle_norm_sq),
        "one_group_relative_rms_noise": np.sqrt(sums.variance_trace / sums.oracle_norm_sq),
        "one_group_relative_rmse": np.sqrt((sums.bias_sq + sums.variance_trace) / sums.oracle_norm_sq),
    })

    # The existing result uses a separate expectation formula for this fixture.
    published = pd.read_csv(OUT / "two_token_reward.csv")
    aliases = {"TIS": "TIS cap 2", "TIS+SC": "TIS cap 2 + SC"}
    for row in published.itertuples():
        key = (row.case, aliases.get(row.method, row.method))
        np.testing.assert_allclose(
            summary.loc[key].iloc[:2],
            [row.relative_l2_error, row.one_group_relative_rms_noise],
            atol=1e-10,
            rtol=0,
        )
    columns = ["case", "full_path_ratio", "on_policy_peer_law", "oracle_norm_sq", "bias_sq"]
    peers = pd.DataFrame(controls, columns=columns).groupby(columns[:3])[columns[3:]].sum()
    peers["relative_bias"] = np.sqrt(peers.bias_sq / peers.oracle_norm_sq)
    out.mkdir(exist_ok=True, parents=True)
    puzzles.to_csv(out / "oracle_puzzles.csv", index=False)
    summary.to_csv(out / "oracle_methods.csv")
    peers[["relative_bias"]].to_csv(out / "oracle_peer_controls.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/forensics/tis_scrutiny")
    run(parser.parse_args().out)
