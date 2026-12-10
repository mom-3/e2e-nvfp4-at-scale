"""Test reward concentration at equal wins and the reference-KL diagnostic at fixed logits."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import binom
from stage2_lag_replay import SCORES, distributions

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/forensics/stage2_mechanism"


def mix_at_equal_wins(records):
    """Directly standardize the two arms to their overlapping batch-win distributions."""
    data = records.copy()
    data["hundred"] = (data.step - 1) // 100
    data["mixed"] = data.covered - data.all_win_groups
    data["positive"] = data.wins - 8 * data.all_win_groups
    data["negative"] = 8 * data.mixed - data.positive
    assert ((data.positive >= data.mixed) & (data.negative >= data.mixed)).all()
    fields = ["wins", "covered", "all_win_groups", "mixed", "positive", "negative"]
    summary = []
    contrasts = []
    for window, start in [("all", 1), ("after_frozen", 66), ("last100", 501)]:
        window_data = data[data.step >= start]
        for (precision, lag), batch in window_data.groupby(["precision", "lag"]):
            summary.append(
                dict(
                    precision=precision,
                    lag=lag,
                    window=window,
                    steps=len(batch),
                    **batch[fields].sum().to_dict(),
                )
            )
        for precision, batch in window_data.groupby("precision"):
            for low, high in [(0, 64), (2, 64), (0, 32), (16, 64), (32, 64)]:
                arms = [batch[batch.lag == lag].copy() for lag in [low, high]]
                for width in [1, 4]:
                    moments = []
                    for arm in arms:
                        arm["bin"] = arm.wins // width
                        by = arm.groupby(["hundred", "bin"])
                        moments.append(by[fields].mean().assign(count=by.size()))
                    paired = moments[0].join(
                        moments[1], how="inner", lsuffix="_low", rsuffix="_high"
                    )
                    weight = paired[["count_low", "count_high"]].min(axis=1)
                    result = {
                        "precision": precision,
                        "low": low,
                        "high": high,
                        "window": window,
                        "win_bin_width": width,
                        "overlap_steps_per_arm": weight.sum(),
                        "eligible_steps_per_arm": len(arms[0]),
                        "strata": len(paired),
                    }
                    for key in fields:
                        for side in ["low", "high"]:
                            result[key + "_" + side] = np.average(
                                paired[key + "_" + side], weights=weight
                            )
                    if width == 1:
                        np.testing.assert_allclose(
                            result["wins_low"], result["wins_high"]
                        )
                    contrasts.append(result)
    return pd.DataFrame(summary), pd.DataFrame(contrasts)


def checkpoint_scores(precision, activation, version, tag):
    return distributions(SCORES / f"50m_{precision}_lag2_{version}_{activation}", tag)


def kl_sampling_test():
    """Hold the learner, reference, and prefixes fixed, changing only the action measure."""
    rows = []
    for precision, activations, steps in [
        ("bf16", ["bf16"], [600]),
        ("nvfp4", ["nvfp4", "bf16"], [350, 400]),
    ]:
        for activation in activations:
            scores = partial(checkpoint_scores, precision, activation)
            sft = scores("sft", "sft")
            for step in steps:
                policy = scores(step, "t")
                learner, reference = policy["full"], sft["full"]
                log_ratio = np.clip(reference - learner, -20, 20)
                penalty = np.minimum(np.expm1(log_ratio) - log_ratio, 10.0)
                true_kl = (np.exp(learner) * (learner - reference)).sum(-1)
                behavior = {
                    "learner_full": (step, learner),
                    "learner_cached": (step, policy["cached"]),
                    "two_updates_old_cached": (
                        step - 2,
                        scores(step, "tminus2")["cached"],
                    ),
                    "sft_cached": (0, sft["cached"]),
                }
                if step == 400:
                    behavior["fifty_updates_old_cached"] = (
                        350,
                        scores(350, "t")["cached"],
                    )
                for which, (version, logp) in behavior.items():
                    measured = (np.exp(logp) * penalty).sum(-1)
                    rows.append(
                        {
                            "precision": precision,
                            "activation": activation,
                            "learner": step,
                            "behavior": which,
                            "behavior_version": version,
                            "puzzles": measured.shape[0],
                            "positions": measured.size,
                            "exact_learner_to_sft_kl": true_kl.mean(),
                            "expected_reported_penalty": measured.mean(),
                        }
                    )
    return pd.DataFrame(rows)


def temperature_test():
    """Fit the best single temperature on SFT logits to each recovered rollout policy."""
    rows = []
    for precision, step in [("bf16", 600), ("nvfp4", 350), ("nvfp4", 400)]:
        sft = distributions(SCORES / f"50m_{precision}_lag2_sft_{precision}", "sft")
        trained = distributions(
            SCORES / f"50m_{precision}_lag2_{step}_{precision}", "t"
        )
        for layout in ["cached", "full"]:
            before, after = sft[layout], trained[layout]
            for positions, subset in [
                ("all_six", slice(None)),
                ("destination", slice(-1, None)),
            ]:
                old, new = before[:, subset], after[:, subset]
                prob = np.exp(new)

                loss = partial(scaled_sft_kl, sft=old, learner=new, prob=prob)
                base = loss(1.0)
                fit = minimize_scalar(loss, method="bounded", bounds=(0.01, 20))
                assert (
                    fit.success and 0.011 < fit.x < 19.99 and fit.fun <= base + 1.0e-12
                )
                rows.append(
                    {
                        "precision": precision,
                        "step": step,
                        "layout": layout,
                        "sample": positions,
                        "positions": prob.shape[0] * prob.shape[1],
                        "best_temperature": 1 / fit.x,
                        "unscaled_kl": base,
                        "residual_kl": fit.fun,
                        "fraction_kl_explained": 1 - fit.fun / base,
                        "top_token_changes": (old.argmax(-1) != new.argmax(-1)).sum(),
                    }
                )
    return pd.DataFrame(rows)


def scaled_sft_kl(beta, sft, learner, prob):
    logp = sft * beta
    logp -= logsumexp(logp, axis=-1, keepdims=True)
    return (prob * (learner - logp)).sum(-1).mean()


def expected_advantage_magnitude(success, outcome):
    """Condition on one draw, then average its normalized advantage over the other seven."""
    others = np.arange(8)
    fraction = (others + outcome) / 8
    sample_std = np.sqrt((8 / 7) * fraction * (1 - fraction))
    absolute_adv = np.abs(outcome - fraction) / (sample_std + 1e-6)
    return (binom.pmf(others, 7, success) * absolute_adv).sum(-1, keepdims=True)


def destination_clipping():
    """Exact G=8 signed clip rates for a single rewarded destination decision per puzzle."""
    rows = []
    for precision, activation, step in [
        ("bf16", "bf16", 600),
        ("nvfp4", "nvfp4", 400),
        ("nvfp4", "bf16", 400),
    ]:
        folder = SCORES / f"50m_{precision}_lag2_{step}_{activation}"
        contexts = json.loads((folder / "contexts.json").read_text())
        target = [row["target"] for row in contexts]
        logits = distributions(folder, "t")
        old = {0: logits["cached"], 2: distributions(folder, "tminus2")["cached"]}
        if step == 400:
            earlier = SCORES / f"50m_{precision}_lag2_350_{activation}"
            assert contexts == json.loads((earlier / "contexts.json").read_text())
            old[50] = distributions(earlier, "t")["cached"]
        for age, behavior in old.items():
            logp = behavior[:, -1]
            p = np.exp(logp)
            log_ratio = logits["full"][:, -1] - logp
            correct = np.zeros_like(log_ratio, dtype=bool)
            correct[np.arange(len(contexts)), target] = True
            success = p[correct][:, None]
            # A correct action has positive group advantage only if a peer fails;
            # a wrong action has negative advantage only if a peer succeeds.
            pos = p * correct * (1 - success**7)
            neg = p * ~correct * (1 - (1 - success) ** 7)
            # The vanilla gradient coefficient is |A| r on a sampled token. The
            # expectation under the behavior multiplies r by the behavior probability.
            learner_prob = np.exp(logits["full"][:, -1])
            positive_mass = (
                learner_prob * correct * expected_advantage_magnitude(success, 1)
            )
            negative_mass = (
                learner_prob * ~correct * expected_advantage_magnitude(success, 0)
            )
            upper = log_ratio > np.log(1.2)
            lower = log_ratio < np.log(0.8)
            np.testing.assert_allclose(
                (pos + neg).sum(1), (1 - success**8 - (1 - success) ** 8).ravel()
            )
            rows.append(
                {
                    "precision": precision,
                    "activation": activation,
                    "learner": step,
                    "age": age,
                    "puzzles": len(contexts),
                    "mean_correct_probability": success.mean(),
                    "fraction_positive_clipped": pos[upper].sum() / pos.sum(),
                    "fraction_negative_clipped": neg[lower].sum() / neg.sum(),
                    "positive_coefficient_mass_removed": positive_mass[upper].sum()
                    / positive_mass.sum(),
                    "negative_coefficient_mass_removed": negative_mass[lower].sum()
                    / negative_mass.sum(),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    kl_sampling_test().to_csv(args.out / "reference_kl_replay.csv", index=False)
    temperature_test().to_csv(args.out / "temperature_replay.csv", index=False)
    destination_clipping().to_csv(args.out / "destination_clipping.csv", index=False)
    if not args.replay_only:
        data = pd.read_csv(args.out / "training_steps.csv.gz")
        summary, contrasts = mix_at_equal_wins(data)
        summary.to_csv(args.out / "training_credit.csv", index=False)
        contrasts.to_csv(args.out / "equal_win_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
