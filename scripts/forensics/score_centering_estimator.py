"""Replay exact score centering on rewarded version-348 NVFP4 samples.

The measured gradient is the direct FP32 output-weight gradient, holding hidden
features fixed, with the historical two 16-row token means. Four G=8 prompt
groups and their 256-token capped continuations are from the committed signed
clipping fixture. This is a local estimator comparison, not a training run.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/forensics"
FIXTURE = RESULTS / "stage2_mechanism/rewarded_nvfp4.npz"
sys.path.insert(0, str(ROOT))


def collect(cache, bundle):
    import torch
    from stage2_mechanism_clipping import digest
    from transformers import AutoModelForCausalLM, GenerationConfig

    from llm_tokens.chess.projection_precision import prepare_training_model

    with np.load(FIXTURE) as data:
        ids = torch.from_numpy(data["ids"].astype("int64"))
        valid = torch.from_numpy(data["valid"])
        reference_delta = data["dlogp_2"]
        settings = {
            name: int(data[name])
            for name in ("seed", "torch_threads", "response_limit")
        }
        expected_hash = json.loads(str(data["checkpoint_sha256"]))["350"]
    torch.set_num_threads(settings["torch_threads"])
    path = cache / "stage2_learners/50m_nvfp4_lag2/global_step_350/actor/learner.pt"
    assert digest(path) == expected_hash
    checkpoint = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    assert checkpoint["version"] == 350 and checkpoint["precision"] == "nvfp4"
    model = AutoModelForCausalLM.from_pretrained(
        cache / "50m_9.2B_nvfp4/sft",
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
    )
    prepare_training_model(model, "nvfp4", "adamw")
    model.eval()
    width = ids.size(1) - valid.size(1)
    prompt = ids[:, :width]
    prompt_mask = (prompt != 0).long()
    assert not (prompt_mask.diff(dim=1) < 0).any()
    actions = ids[:, width:]
    # Capture all 85 probabilities from the exact cached rollout. Preserve the
    # original generation batch shape, controls and CPU thread count.
    with torch.no_grad():
        model.load_state_dict(checkpoint["snapshots"][348], strict=True)
        torch.manual_seed(settings["seed"])
        output = model.generate(
            input_ids=prompt,
            attention_mask=prompt_mask,
            max_new_tokens=settings["response_limit"],
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=True,
            generation_config=GenerationConfig(
                do_sample=True,
                top_k=0,
                top_p=1.0,
                temperature=1.0,
                eos_token_id=[1, 84],
                pad_token_id=0,
            ),
        )
        torch.testing.assert_close(output.sequences, ids, atol=0, rtol=0)
        behavior = torch.stack(output.scores, 1).float().log_softmax(-1)
        print("Reproduced all archived action IDs.", flush=True)
        model.load_state_dict(checkpoint["model"], strict=True)
        mask = torch.cat([prompt_mask, valid.long()], 1)
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        current, hidden = [], []
        for start in (0, 16):
            group = slice(start, start + 16)
            recorded = []

            def capture(module, args, recorded=recorded):
                recorded.append(args[0][:, width - 1 : -1].detach().clone())

            handle = model.lm_head.register_forward_pre_hook(capture)
            try:
                logits = model(
                    input_ids=ids[group],
                    attention_mask=mask[group],
                    position_ids=pos[group],
                    use_cache=False,
                ).logits
            finally:
                handle.remove()
            learner = logits[:, width - 1 : -1].float().log_softmax(-1)
            assert len(recorded) == 1 and recorded[0].shape[:2] == learner.shape[:2]
            current.append(learner)
            hidden.append(recorded[0].float())
        learner = torch.cat(current)
    sampled = (learner - behavior).gather(-1, actions[..., None]).squeeze(-1)
    delta_error = np.max(
        np.abs(sampled[valid].numpy() - reference_delta[valid.numpy()])
    )
    assert delta_error < 2e-5, delta_error
    print(
        "Max absolute discrepancy against the archived sampled-token delta:",
        delta_error,
        flush=True,
    )
    np.savez_compressed(
        bundle,
        behavior=behavior.numpy(),
        learner=learner.numpy(),
        hidden=torch.cat(hidden).numpy(),
        sampled_delta_max_error=delta_error,
        checkpoint_sha256=expected_hash,
        fixture_sha256=digest(FIXTURE),
    )


def gradient_comparison(bundle, out):
    with np.load(bundle) as data:
        q = softmax(data["behavior"].astype("float64"), axis=-1)
        p = softmax(data["learner"].astype("float64"), axis=-1)
        hidden = data["hidden"].astype("float64")
        error = float(data["sampled_delta_max_error"])
        assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == str(
            data["fixture_sha256"]
        )
    with np.load(FIXTURE) as fixture:
        valid = fixture["valid"]
        actions = fixture["ids"][:, -valid.shape[1] :]
        rewards = fixture["rewards"].astype("float64")
    advantages = (rewards - rewards.mean(1, keepdims=True)) / (
        rewards.std(1, ddof=1, keepdims=True) + 1e-6
    )
    np.testing.assert_allclose(advantages.sum(1), 0.0, atol=1e-12)
    adv = advantages.reshape(-1, 1, 1)
    rows, tokens = np.indices(actions.shape)
    r = p / q
    assert np.isfinite(r).all() and (r > 0).all()
    chosen_ratio = r[rows, tokens, actions][..., None]
    assert np.abs(np.log(chosen_ratio[..., 0][valid])).max() < 20
    score = -p.copy()
    score[rows, tokens, actions] += 1
    drift = q - p
    tis = np.minimum(r, 2)
    w = tis[rows, tokens, actions][..., None]
    qw = q * tis
    weighted_drift = qw - qw.sum(-1, keepdims=True) * p
    ppo_mask = ((adv > 0) & (chosen_ratio <= 1.2)) | (
        (adv < 0) & (chosen_ratio >= 0.8) & (chosen_ratio <= 3)
    )
    updates = {
        "PG": score,
        "SC": score - drift,
        "TIS2": w * score,
        "TIS2+SC": w * score - weighted_drift,
        "PPO": ppo_mask * chosen_ratio * score,
    }
    records = []
    for start, end in [(0, 1), (0, 32), (0, valid.shape[1])]:
        v = valid[:, start:end]
        # Loss/group valid-token denominators differ, replicating the production
        # actor's mean over microbatch token-means. Use the same weighting for all arms.
        wrow = np.repeat([1 / v[:16].sum(), 1 / v[16:].sum()], 16) / 2
        weights = v * wrow[:, None]
        features = hidden[:, start:end].reshape(-1, hidden.shape[-1])
        outputs = {}
        for name, action_score in updates.items():
            dz = weights[..., None] * adv * action_score[:, start:end]
            outputs[name] = dz.reshape(-1, dz.shape[-1]).T @ features
        for baseline, comparator in [
            ("PG", "SC"),
            ("TIS2", "TIS2+SC"),
            ("PPO", "PG"),
            ("PPO", "SC"),
            ("PPO", "TIS2+SC"),
        ]:
            a, b = outputs[baseline].ravel(), outputs[comparator].ravel()
            if end == 1 and (baseline, comparator) in [
                ("PG", "SC"),
                ("TIS2", "TIS2+SC"),
            ]:
                np.testing.assert_allclose(a, b, atol=5e-8)
            records.append(
                {
                    "behavior_version": 348,
                    "learner_version": 350,
                    "start_index": start,
                    "end_exclusive": end,
                    "prefixes": int(v.sum()),
                    "draws": len(v),
                    "baseline": baseline,
                    "comparator": comparator,
                    "baseline_norm": np.linalg.norm(a),
                    "comparator_norm": np.linalg.norm(b),
                    "change_over_baseline": np.linalg.norm(b - a) / np.linalg.norm(a),
                    "cosine": np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)),
                    "sampled_delta_max_error": error,
                }
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/forensics_ckpts"))
    parser.add_argument(
        "--bundle", type=Path, default=Path("/tmp/score_centering_rewarded_nv348.npz")
    )
    parser.add_argument(
        "--out", type=Path, default=RESULTS / "score_centering/rewarded_head.csv"
    )
    args = parser.parse_args()
    if not args.bundle.exists():
        collect(args.cache, args.bundle)
    gradient_comparison(args.bundle, args.out)


if __name__ == "__main__":
    main()
