"""Replay complete 85-way conditional distributions at two fixed policy versions.

Run --collect {bf16,nvfp4} with the four local Stage 2 learners to remake each
logit fixture. --complete-heldout scores the missing BF550 benchmark reference.
No arguments recomputes the distribution statistics and the signed probability
difference vectors in float64 from the committed logit fixtures.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/forensics/score_centering"
CACHE = Path("/tmp/forensics_ckpts")
PROMPT = 206
WIDTH = 32
STEPS = {"nvfp4": (350, 400), "bf16": (550, 600)}
CHECKPOINT_SHA256 = {
    ("nvfp4", 350): "10d272e9736a0347b207edf8e9c7994f6156c1b63813e7504b8fe43f79821355",
    ("nvfp4", 400): "eeea43c12fa6e6328ec024a7e9b5f72828a2bf604aaf2ebec01da289e73b94c3",
    ("bf16", 550): "068e43f5e11cadc93c96189654cfc10d66f892a2fe57fe1cd24e4fb31115f1c9",
    ("bf16", 600): "f702b091f65f5e3af39e2caedd0de21a8a339882a67a227117067ecc7ab967dc",
}
DEPLOYED_QUANTIZER = "ac1693fce148374b08dc70cf34e271d5623af1a917aab28608bb6cb85be789a6"


def inputs():
    """The first rollout per puzzle from each precision, with original prompt padding."""
    rows = []
    for source in ("nvfp4", "bf16"):
        with np.load(
            ROOT / f"results/forensics/stage2_mechanism/rewarded_{source}.npz"
        ) as f:
            assert f["ids"].shape[1] - f["valid"].shape[1] == PROMPT
            assert f["valid"][::8, : WIDTH + 1].all()
            rows.extend(f["ids"][::8, : PROMPT + WIDTH])
    ids = torch.tensor(np.stack(rows), dtype=torch.long)
    mask = (ids != 0).long()
    return ids, mask, (mask.cumsum(1) - 1).clamp_min(0)


def sha(path):
    with path.open("rb") as stream:
        hash_value = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hash_value.update(chunk)
        return hash_value.hexdigest()


def model_at(precision, step, cache=CACHE):
    from transformers import AutoModelForCausalLM

    deployed = Path(cache) / "s2"
    sys.path.insert(0, str(deployed))
    from llm_tokens.chess import projection_precision

    assert sha(Path(projection_precision.__file__)) == DEPLOYED_QUANTIZER
    folder = (
        Path(cache) / f"stage2_learners/50m_{precision}_lag2/global_step_{step}/actor"
    )
    weights = folder / "learner.pt"
    receipt = json.loads((folder / "learner.receipt.json").read_text())
    assert sha(weights) == receipt["sha256"] == CHECKPOINT_SHA256[precision, step]
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    assert (state["version"], state["lag"], state["precision"]) == (step, 2, precision)
    model = AutoModelForCausalLM.from_pretrained(
        Path(cache) / f"50m_9.2B_{precision}/sft",
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
    )
    projection_precision.prepare_training_model(model, precision, "adamw")
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


@torch.no_grad()
def score(model, ids, mask, pos, width=WIDTH):
    full = model(
        input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False
    ).logits
    start = ids.shape[1] - width
    prefill = model(
        input_ids=ids[:, :start],
        attention_mask=mask[:, :start],
        position_ids=pos[:, :start],
        use_cache=True,
    )
    past = prefill.past_key_values
    cached = []
    for i in range(start, ids.shape[1]):
        output = model(
            input_ids=ids[:, i : i + 1],
            attention_mask=mask[:, : i + 1],
            position_ids=pos[:, i : i + 1],
            past_key_values=past,
            use_cache=True,
        )
        past = output.past_key_values
        cached.append(output.logits)
    return {
        "full": full[:, start:].float().numpy(),
        "cached": torch.cat(cached, 1).float().numpy(),
    }


def collect(precision, cache, out):
    ids, mask, pos = inputs()
    arrays = {"ids": ids.numpy(), "mask": mask.numpy(), "pos": pos.numpy()}
    with torch.no_grad():
        for tag, step in zip(("old", "new"), STEPS[precision], strict=True):
            model = model_at(precision, step, cache)
            for layout, value in score(model, ids, mask, pos).items():
                assert value.shape == (8, WIDTH, 85) and np.isfinite(value).all()
                arrays[f"{tag}_{layout}"] = value
            del model
            print(precision, tag, step, flush=True)
    np.savez_compressed(out / f"{precision}_rollout.npz", **arrays)


def complete_heldout(cache, out):
    """Score BF550 on the same held-out prefixes as the earlier native probes."""
    from stage2_lag_replay import SCORES

    contexts = json.loads((SCORES / "50m_bf16_lag2_600_bf16/contexts.json").read_text())
    model = model_at("bf16", 550, cache)
    outputs = {"full": [], "cached": []}
    for start in range(0, len(contexts), 4):
        selected = [row["input_ids"] for row in contexts[start : start + 4]]
        length = max(map(len, selected))
        ids = torch.tensor([[0] * (length - len(seq)) + seq for seq in selected])
        mask = torch.tensor(
            [[0] * (length - len(seq)) + [1] * len(seq) for seq in selected]
        )
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        for kind, z in score(model, ids, mask, pos, width=6).items():
            outputs[kind].append(torch.from_numpy(z).log_softmax(-1).numpy())
    np.savez_compressed(
        out / "bf16_550_heldout.npz",
        **{k: np.concatenate(v) for k, v in outputs.items()},
    )


def heldout_logs(precision, out):
    from stage2_lag_replay import SCORES, distributions

    logs = {}
    reference = json.loads(
        (SCORES / "50m_bf16_lag2_600_bf16/contexts.json").read_text()
    )
    for tag, version in zip(("old", "new"), STEPS[precision], strict=True):
        if precision == "bf16" and tag == "old":
            with np.load(out / "bf16_550_heldout.npz") as f:
                scores = {
                    k: z.astype(np.float64)
                    - logsumexp(z.astype(np.float64), axis=-1, keepdims=True)
                    for k, z in f.items()
                }
        else:
            directory = SCORES / f"50m_{precision}_lag2_{version}_{precision}"
            assert json.loads((directory / "contexts.json").read_text()) == reference
            scores = distributions(directory, "t")
        logs.update({f"{tag}_{k}": v for k, v in scores.items()})
    assert all(v.shape == (16, 6, 85) for v in logs.values())
    return logs


def cos(u, v):
    denominator = np.linalg.norm(u) * np.linalg.norm(v)
    return np.vdot(u, v) / denominator if denominator else np.nan


def kl(logp, logq):
    return np.mean(np.sum(np.exp(logp) * (logp - logq), axis=-1))


def measures(logs, path):
    a, b, c, d = (
        np.exp(logs[k]) for k in ("old_cached", "old_full", "new_cached", "new_full")
    )
    if path == "via_old_full":
        tim, age = a - b, b - d
    elif path == "via_new_cached":
        tim, age = c - d, a - c
    else:
        tim, age = ((a - b) + (c - d)) / 2, ((b - d) + (a - c)) / 2
    total = a - d
    np.testing.assert_allclose(tim + age, total, atol=3e-16)
    for delta in (tim, age, total):
        np.testing.assert_allclose(delta.sum(axis=-1), 0, atol=4e-14)
    t, s = np.linalg.norm(tim), np.linalg.norm(age)
    tnorm = np.linalg.norm(tim, axis=-1)
    snorm = np.linalg.norm(age, axis=-1)
    keep = (tnorm > 1e-14) & (snorm > 1e-14)
    token_cos = (tim * age).sum(-1)[keep] / (tnorm[keep] * snorm[keep])
    n = total.size // total.shape[-1]
    return {
        "prefixes": n,
        "tim_tv_mean": 0.5 * np.abs(tim).sum(-1).mean(),
        "stale_tv_mean": 0.5 * np.abs(age).sum(-1).mean(),
        "combined_tv_mean": 0.5 * np.abs(total).sum(-1).mean(),
        "tim_l2_rms": t / np.sqrt(n),
        "stale_l2_rms": s / np.sqrt(n),
        "combined_l2_rms": np.linalg.norm(total) / np.sqrt(n),
        "concat_cos": cos(tim, age),
        "concat_ratio": s / t,
        "mean_context_cos": token_cos.mean(),
        "median_context_cos": np.median(token_cos),
        "context_fraction_cos_lt_minus_point2": np.mean(token_cos < -0.2),
        "cos_of_vocab_mean": cos(tim.mean((0, 1)), age.mean((0, 1))),
        "mean_prefix_dot": np.vdot(tim, age) / n,
        "version_layout_interaction_half_norm2_mean": np.square(
            ((a - b) - (c - d)) / 2
        ).sum()
        / n,
        "relative_cross_energy": 2 * np.vdot(tim, age) / (t * t + s * s),
        "true_kl_oldfull_newfull": kl(logs["old_full"], logs["new_full"]),
        "kl_oldcached_oldfull": kl(logs["old_cached"], logs["old_full"]),
        "kl_newcached_newfull": kl(logs["new_cached"], logs["new_full"]),
        "kl_oldcached_newcached": kl(logs["old_cached"], logs["new_cached"]),
        "kl_oldcached_newfull": kl(logs["old_cached"], logs["new_full"]),
        "tim_persistence_cos": cos(a - b, c - d),
        "age_across_layout_cos": cos(b - d, a - c),
    }


def tis_score(logs, sampler):
    """Expected weighted logit score under TIS capped at two, with full support."""
    p = np.exp(logs["new_full"])
    q = np.exp(logs[sampler])
    retained = np.minimum(p, 2 * q)
    lost = p - retained
    loss_mass = lost.sum(-1, keepdims=True)
    raw = q - p
    residual = p * loss_mass - lost
    np.testing.assert_allclose(
        residual, retained - p * retained.sum(-1, keepdims=True), atol=3e-14
    )
    np.testing.assert_allclose(residual.sum(-1), 0, atol=3e-14)
    n = p.shape[0] * p.shape[1]
    return {
        "sampler": sampler,
        "prefixes": n,
        "raw_rms": np.linalg.norm(raw) / np.sqrt(n),
        "tis_rms": np.linalg.norm(residual) / np.sqrt(n),
        "rms_ratio": np.linalg.norm(residual) / np.linalg.norm(raw),
        "tis_raw_cos": cos(residual, raw),
        "p_mass_removed_mean": loss_mass.mean(),
        "q_mass_over_cap_mean": (q * (p > 2 * q)).sum(-1).mean(),
        "max_removed_mass_in_one_prefix": loss_mass.max(),
    }


def summarize(out):
    records = []
    tis_rows = []
    ids, mask, pos = inputs()
    for precision in STEPS:
        with np.load(out / f"{precision}_rollout.npz") as f:
            for name, expected in [("ids", ids), ("mask", mask), ("pos", pos)]:
                np.testing.assert_array_equal(f[name], expected.numpy())
            logs = {}
            for key in ("old_full", "old_cached", "new_full", "new_cached"):
                z = f[key].astype(np.float64)
                logs[key] = z - logsumexp(z, axis=-1, keepdims=True)
            for sampler in ("new_cached", "old_cached"):
                tis_rows.append({"precision": precision, **tis_score(logs, sampler)})
            old_full = np.exp(logs["old_full"])
            np.savez_compressed(
                out / f"{precision}_delta_q.npz",
                tim=np.exp(logs["old_cached"]) - old_full,
                stale=old_full - np.exp(logs["new_full"]),
            )
            subsets = {
                "all": np.arange(8),
                "nv_trajectories": np.arange(4),
                "bf_trajectories": np.arange(4, 8),
            }
            for i in range(4):
                subsets[f"puzzle_{i}"] = np.array([i, i + 4])
                subsets[f"omit_puzzle_{i}"] = np.flatnonzero(np.arange(8) % 4 != i)
            for subset, indexes in subsets.items():
                selected = {k: v[indexes] for k, v in logs.items()}
                for path in ("via_old_full", "via_new_cached", "symmetric"):
                    records.append(
                        {
                            "precision": precision,
                            "old": STEPS[precision][0],
                            "new": STEPS[precision][1],
                            "path": path,
                            "subset": subset,
                            **measures(selected, path),
                        }
                    )
        logs = heldout_logs(precision, out)
        for path in ("via_old_full", "via_new_cached", "symmetric"):
            records.append(
                {
                    "precision": precision,
                    "old": STEPS[precision][0],
                    "new": STEPS[precision][1],
                    "path": path,
                    "subset": "heldout_B34",
                    **measures(logs, path),
                }
            )
    pd.DataFrame(tis_rows).to_csv(out / "tis_residual.csv", index=False)
    pd.DataFrame(records).to_csv(out / "probability_geometry.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", choices=STEPS)
    parser.add_argument("--complete-heldout", action="store_true")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.collect:
        torch.set_num_threads(2)
        collect(args.collect, args.cache, args.out)
    elif args.complete_heldout:
        torch.set_num_threads(1)
        complete_heldout(args.cache, args.out)
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()
