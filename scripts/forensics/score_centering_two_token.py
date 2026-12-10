"""Exact expected G=8 logit updates on a two-token chess suffix with a known reward."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import binom
from stage2_lag_replay import ROOT, SCORES, distributions

OUT = ROOT / "results/forensics/score_centering"
CONTEXTS = SCORES / "50m_nvfp4_lag2_350_nvfp4/contexts.json"


def collect_mismatch(out, cache):
    """Replay the historical BF16 SFT under the native W4A4 sampler on the same IDs."""
    import torch
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, str(cache / "s2"))
    from policy_probe import replay

    from llm_tokens.chess.projection_precision import prepare_training_model

    ctx = json.loads(CONTEXTS.read_text())
    rows = [(d["puzzle"], d["input_ids"], d["target"]) for d in ctx]
    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(
        cache / "50m_9.2B_bf16/sft",
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
    )
    prepare_training_model(model, "nvfp4", "adamw")
    model.tie_weights()
    model.eval()
    assert model.config.tie_word_embeddings
    cached = []
    with torch.no_grad():
        for i in range(0, len(rows), 4):
            _, scores = replay(model, rows[i : i + 4])
            cached.append(scores.cpu().numpy())
    np.savez_compressed(out / "mismatch_sft_cached.npz", logp=np.concatenate(cached))


def focal_adv(prob, own):
    peers = np.arange(8)
    mean = (peers + own) / 8
    std = np.sqrt(8 / 7 * mean * (1 - mean))
    return binom.pmf(peers, 7, prob) @ ((own - mean) / (std + 1.0e-6))


def score_gradient(p, mass):
    return mass - p * mass.sum()


def updates(p, q, targets):
    """Per-puzzle expected sum of focal token updates. Errors enter an absorbing state."""
    a, b = targets
    win = q[0, a] * q[1, b]
    positive, negative = focal_adv(win, 1), focal_adv(win, 0)
    methods = {key: [] for key in ["PG", "SC", "TIS", "TIS+SC", "PPO"]}
    for step, (probs, behavior, target) in enumerate(zip(p, q, targets, strict=True)):
        reach = 1.0 if step == 0 else q[0, a]
        success = np.zeros_like(probs)
        success[target] = q[1, b] if step == 0 else 1.0
        advantages = positive * success + negative * (1 - success)
        mean = behavior @ advantages
        if step == 0:
            np.testing.assert_allclose(mean, 0, atol=1.0e-12)
        ratio = probs / behavior
        for key, contributions in methods.items():
            if key == "PPO":
                up = ratio * (ratio <= 1.2)
                down = ratio * ((ratio >= 0.8) & (ratio <= 3.0))
                mass = behavior * (
                    success * positive * up + (1 - success) * negative * down
                )
            else:
                weight = (
                    np.minimum(ratio, 2.0)
                    if key.startswith("TIS")
                    else np.ones_like(ratio)
                )
                mass = behavior * weight * advantages
                if "SC" in key:
                    mass -= mean * behavior * weight
            contributions.append(reach * score_gradient(probs, mass))
    return {key: np.array(value) for key, value in methods.items()}


def group_variance(p, q, targets, method, expected):
    """Trace of covariance of an eight-draw group update, including random peer rewards."""
    vocab = p.shape[-1]
    win = np.prod(q[np.arange(2), targets])
    scores = np.eye(vocab)[None, :, :] - p[:, None, :]
    ratio = p / q
    if method == "PPO":
        positive = scores * (ratio * (ratio <= 1.2))[:, :, None]
        negative = scores * (ratio * (ratio >= 0.8) * (ratio <= 3.0))[:, :, None]
    else:
        weight = np.minimum(ratio, 2.0) if method.startswith("TIS") else np.ones_like(q)
        values = scores * weight[:, :, None]
        if "SC" in method:
            values -= (q[:, :, None] * values).sum(1, keepdims=True)
        positive = negative = values
    a, b = targets
    winning = np.concatenate([positive[0, a], positive[1, b]])
    # A failed trajectory either makes the wrong first choice or reaches the
    # second state and makes the wrong second choice. Each has 84 possible paths.
    wrong_a = np.arange(vocab) != a
    wrong_b = np.arange(vocab) != b
    first_miss = np.column_stack([negative[0, wrong_a], np.zeros((vocab - 1, vocab))])
    second_miss = np.column_stack(
        [np.repeat(negative[0, a, None], vocab - 1, axis=0), negative[1, wrong_b]]
    )
    failures = np.vstack([first_miss, second_miss])
    failure_prob = np.concatenate([q[0, wrong_a], q[0, a] * q[1, wrong_b]]) / (1 - win)
    mean_failure = failure_prob @ failures
    var_failure = failure_prob @ ((failures - mean_failure) ** 2).sum(1)
    counts = np.arange(9)
    fraction = counts / 8
    sd = np.sqrt(8 / 7 * fraction * (1 - fraction)) + 1.0e-6
    pos_adv, neg_adv = (1 - fraction) / sd, -fraction / sd
    means = (fraction * pos_adv)[:, None] * winning + ((1 - fraction) * neg_adv)[
        :, None
    ] * mean_failure
    pmf = binom.pmf(counts, 8, win)
    np.testing.assert_allclose(pmf @ means, expected.ravel(), atol=1.0e-11)
    return pmf @ (
        ((means - expected.ravel()) ** 2).sum(1)
        + (8 - counts) / 64 * neg_adv**2 * var_failure
    )


def run(out):
    sft = "50m_nvfp4_lag2_sft_nvfp4"
    bf = "50m_bf16_lag2_sft_bf16"
    nv350 = distributions(SCORES / "50m_nvfp4_lag2_350_nvfp4", "t")
    nv400 = distributions(SCORES / "50m_nvfp4_lag2_400_nvfp4", "t")
    orig = distributions(SCORES / sft, "sft")
    base_bf = distributions(SCORES / bf, "sft")
    with np.load(out / "mismatch_sft_cached.npz") as data:
        mismatch = data["logp"].astype(float)
        mismatch -= logsumexp(mismatch, axis=-1, keepdims=True)
    cases = {
        "BF16 SFT": (base_bf["full"], base_bf["cached"]),
        "NVFP4 SFT": (orig["full"], orig["cached"]),
        "Mismatch SFT": (base_bf["full"], mismatch),
        "NVFP4 350 to 400": (nv400["full"], nv350["cached"]),
    }
    ctx = json.loads(CONTEXTS.read_text())
    rows = []
    for case, (learner, sampler) in cases.items():
        estimates = []
        variances = []
        targets = []
        for i, row in enumerate(ctx):
            answer = (row["input_ids"][-1], row["target"])
            p = np.exp(learner[i, -2:])
            q = np.exp(sampler[i, -2:])
            reference = updates(p, p, answer)
            for on_policy in reference.values():
                np.testing.assert_allclose(on_policy, reference["PG"], atol=1.0e-12)
            estimates.append(updates(p, q, answer))
            variances.append(
                {
                    key: group_variance(p, q, answer, key, grad)
                    for key, grad in estimates[-1].items()
                }
            )
            targets.append(reference["PG"])
        oracle = np.array(targets)
        for key in estimates[0]:
            gradient = np.stack([e[key] for e in estimates])
            rows.append(
                {
                    "case": case,
                    "method": key,
                    "puzzles": len(ctx),
                    "relative_l2_error": np.linalg.norm(gradient - oracle)
                    / np.linalg.norm(oracle),
                    "cosine_to_onpolicy": np.vdot(gradient, oracle)
                    / (np.linalg.norm(gradient) * np.linalg.norm(oracle)),
                    "norm_ratio": np.linalg.norm(gradient) / np.linalg.norm(oracle),
                    "one_group_relative_rms_noise": np.sqrt(
                        sum(v[key] for v in variances)
                    )
                    / np.linalg.norm(oracle),
                }
            )
    pd.DataFrame(rows).to_csv(out / "two_token_reward.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect", action="store_true", help="regenerate the frozen mismatch scores"
    )
    parser.add_argument("--cache", type=Path, default=Path("/tmp/forensics_ckpts"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.collect:
        collect_mismatch(args.out, args.cache)
    run(args.out)
