"""Measure signed PPO clipping on rewarded samples from recovered 50M lag-2 learners.

With --collect, sample eight continuations on each of the four single-move
training prompts used by the earlier SFT pilot. Score those exact actions with
learner policies at ages 0, 2 and 50. By default, analyze the saved per-action
log-ratios, rewards and masks without loading the original learner checkpoints.
The sampling experiment is CPU replay on four selected training prompts, capped
at 256 tokens rather than the 1,024-token production limit. Native BF16 and
NVFP4 generate their own actions. Within each precision actions, denominator,
binary scores and advantages stay fixed across replay ages. Coefficient mass
sums |A| r before any token averaging; it does not include parameter Jacobians.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/forensics/stage2_mechanism"
PUZZLES = ["4DB99", "1ATtY", "4EavW", "3yLvf"]
PRECISIONS = ("bf16", "nvfp4")
sys.path.insert(0, str(ROOT))


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def collect(args, precision):
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    from llm_tokens.chess.projection_precision import prepare_training_model

    sys.path.insert(0, str(ROOT / "rl/verl"))
    from reward_function_multiturn import compute_score_batch

    base = 350 if precision == "nvfp4" else 550
    hashes = {}
    checkpoints = {}
    for version in (base, base + 50):
        folder = (
            args.cache
            / f"stage2_learners/50m_{precision}_lag2/global_step_{version}/actor"
        )
        path = folder / "learner.pt"
        hashes[version] = digest(path)
        assert (
            hashes[version]
            == json.loads((folder / "learner.receipt.json").read_text())["sha256"]
        )
        checkpoints[version] = torch.load(
            path, mmap=True, map_location="cpu", weights_only=True
        )
        ckpt = checkpoints[version]
        assert (ckpt["precision"], ckpt["lag"], ckpt["version"]) == (
            precision,
            2,
            version,
        )
    dataset = args.cache / "data/rl-train.parquet"
    assert (
        digest(dataset)
        == "de8763f8b15759d034a67ae98122ca089ab6ce4e93234087c27c1e66bc9c5f4a"
    )
    examples = [
        r
        for r in pq.read_table(dataset).slice(0, 100).to_pylist()
        if not r["extra_info"]["env_replies"]
    ][:4]
    assert [r["extra_info"]["PuzzleId"] for r in examples] == PUZZLES
    sft = args.cache / f"50m_9.2B_{precision}/sft"
    tokenizer = AutoTokenizer.from_pretrained(sft, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        sft, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    prepare_training_model(model, precision, "adamw")
    model.eval()
    behavior = checkpoints[base]["snapshots"][base - 2]
    model.load_state_dict(behavior, strict=True)
    tokenized = [
        tokenizer.encode(r["prompt"][0]["content"], add_special_tokens=False)
        for r in examples
    ]
    width = max(map(len, tokenized))
    prompt = torch.tensor(
        [[0] * (width - len(t)) + t for t in tokenized]
    ).repeat_interleave(8, 0)
    mask = torch.tensor(
        [[0] * (width - len(t)) + [1] * len(t) for t in tokenized]
    ).repeat_interleave(8, 0)
    print("Sampling", precision, base - 2, flush=True)
    torch.manual_seed(42)
    with torch.no_grad():
        generation = (
            args.cache
            / f"signed_clip_{precision}_v{base - 2}_seed42_threads{args.threads}.npz"
        )
        if generation.exists():
            print("Reading prior draws from", generation, flush=True)
            with np.load(generation, allow_pickle=False) as bundle:
                assert bundle["checkpoint_sha256"].item() == hashes[base]
                ids = torch.from_numpy(bundle["ids"])
                actions = ids[:, width:]
                old = torch.from_numpy(bundle["old"])
                valid = torch.from_numpy(bundle["valid"])
                rewards = bundle["rewards"]
        else:
            rollout = model.generate(
                input_ids=prompt,
                attention_mask=mask,
                max_new_tokens=256,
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
            ids = rollout.sequences
            actions = ids[:, width:]
            old = (
                torch.stack(rollout.scores, 1)
                .float()
                .log_softmax(-1)
                .gather(-1, actions[..., None])
                .squeeze(-1)
            )
            valid = torch.ones_like(actions, dtype=torch.bool)
            for i, row in enumerate(actions.tolist()):
                for j, token in enumerate(row):
                    if token in (0, 1, 84):
                        valid[i, j + int(token != 0) :] = False
                        break
            texts = [
                tokenizer.decode(a[v]) for a, v in zip(actions, valid, strict=True)
            ]
            repeated = [r for r in examples for _ in range(8)]
            rewards = compute_score_batch(
                [r["data_source"] for r in repeated],
                texts,
                [r["reward_model"]["ground_truth"] for r in repeated],
                [r["extra_info"] for r in repeated],
            )
            rewards = np.array([r["score"] for r in rewards], dtype=np.int8).reshape(
                -1, 8
            )
            assert set(np.unique(rewards)) <= {0, 1}
            with generation.with_suffix(".partial").open("wb") as handle:
                np.savez_compressed(
                    handle,
                    ids=ids.numpy(),
                    valid=valid.numpy(),
                    old=old.numpy(),
                    rewards=rewards,
                    checkpoint_sha256=hashes[base],
                )
            generation.with_suffix(".partial").replace(generation)
        print("Reward totals", precision, rewards.sum(axis=1), flush=True)
        mask = torch.cat([mask, valid.long()], 1)
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        result = {
            "valid": valid.numpy(),
            "ids": ids.numpy().astype("int16"),
            "rewards": rewards,
            "torch_threads": args.threads,
            "seed": 42,
            "response_limit": 256,
            "behavior_version": base - 2,
            "puzzles": PUZZLES,
            "checkpoint_sha256": json.dumps(hashes),
        }
        for age, state in (
            (0, behavior),
            (2, checkpoints[base]["model"]),
            (50, checkpoints[base + 50]["snapshots"][base + 48]),
        ):
            age_cache = generation.with_suffix(f".age{age}.npy")
            if age_cache.exists():
                result[f"dlogp_{age}"] = np.load(age_cache, allow_pickle=False)
                continue
            print("Scoring", precision, "age", age, flush=True)
            model.load_state_dict(state, strict=True)
            lp = []
            for start in range(0, len(ids), 16):
                s = slice(start, start + 16)
                logits = model(
                    input_ids=ids[s],
                    attention_mask=mask[s],
                    position_ids=pos[s],
                    use_cache=False,
                ).logits
                pred = logits[:, width - 1 : -1].float().log_softmax(-1)
                lp.append(pred.gather(-1, actions[s, :, None]).squeeze(-1))
            result[f"dlogp_{age}"] = (
                (torch.cat(lp) - old).masked_fill(~valid, 0).numpy()
            )
            with age_cache.with_suffix(".partial").open("wb") as handle:
                np.save(handle, result[f"dlogp_{age}"], allow_pickle=False)
            age_cache.with_suffix(".partial").replace(age_cache)
        np.savez_compressed(args.out / f"rewarded_{precision}.npz", **result)


def historical(out):
    """Tabulate logged ordinary and dual clipping and the terminal coverage it accompanied."""
    source = ROOT / "results/forensics/stage2_lag"
    with (source / "endpoint_counts.csv").open() as f:
        endpoints = {r["run"]: r for r in csv.DictReader(f) if r["tier"] == "B34"}
    with (source / "training_signals.csv").open() as f:
        signals = csv.DictReader(f)
        rows = []
        for r in signals:
            if (
                r["size"] != "50m"
                or r["precision"] not in PRECISIONS
                or r["period"] not in ("all", "last100")
            ):
                continue
            endpoint = endpoints[f"50m_{r['precision']}_lag{r['lag']}"]
            rows.append(
                {
                    "precision": r["precision"],
                    "lag": r["lag"],
                    "period": r["period"],
                    "ordinary_clip_fraction": r["clipfrac"],
                    "negative_dual_fraction": r["clipfrac_lower"],
                    "ref_loss": r["reference_kl"],
                    "grad_norm": r["grad_norm"],
                    "endpoint_b34_pass8": endpoint["pass8"],
                    "wins_per_covered": endpoint["wins_per_covered"],
                }
            )
    assert len(rows) == 28
    with (out / "logged_clipping.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def benchmark_ratio_tails(out):
    """Exact behavior mass in each tail on the 16 fixed B3–B4 benchmark prefixes."""
    from stage2_lag_replay import SCORES, distributions

    rows = []
    for precision, activation, step in (
        ("bf16", "bf16", 600),
        ("nvfp4", "nvfp4", 350),
        ("nvfp4", "bf16", 350),
        ("nvfp4", "nvfp4", 400),
        ("nvfp4", "bf16", 400),
    ):
        prefix = f"50m_{precision}_lag2_"
        folder = SCORES / f"{prefix}{step}_{activation}"
        current = distributions(folder, "t")
        pairs = [(step, current), (step - 2, distributions(folder, "tminus2"))]
        if step == 400:
            earlier = SCORES / f"{prefix}350_{activation}"
            assert json.loads((earlier / "contexts.json").read_text()) == json.loads(
                (folder / "contexts.json").read_text()
            )
            pairs.append((350, distributions(earlier, "t")))
        for version, old in pairs:
            pi = np.exp(old["cached"])
            np.testing.assert_allclose(pi.sum(axis=-1), 1.0)
            ratio = np.exp(current["full"] - old["cached"])
            rows.append(
                {
                    "precision": precision,
                    "activation": activation,
                    "learner_version": step,
                    "behavior_version": version,
                    "age": step - version,
                    "positions": pi.shape[0] * pi.shape[1],
                    "old_mass_ratio_below_0.8": (pi * (ratio < 0.8))
                    .sum(axis=-1)
                    .mean(),
                    "old_mass_ratio_above_1.2": (pi * (ratio > 1.2))
                    .sum(axis=-1)
                    .mean(),
                }
            )
    with (out / "benchmark_ratio_tails.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(args):
    rows = []
    for precision in PRECISIONS:
        with np.load(
            args.out / f"rewarded_{precision}.npz", allow_pickle=False
        ) as data:
            valid = data["valid"]
            actions = data["ids"][:, -valid.shape[1] :]
            assert data["puzzles"].tolist() == PUZZLES
            assert int(data["behavior_version"]) == (
                348 if precision == "nvfp4" else 548
            )
            assert valid.dtype == np.bool_ and np.all(
                np.diff(valid.astype(int), axis=1) <= 0
            )
            for action, mask in zip(actions, valid, strict=True):
                stop = np.flatnonzero(np.isin(action, [0, 1, 84]))
                n = len(mask) if not len(stop) else stop[0] + int(action[stop[0]] != 0)
                assert mask.sum() == n
            for age in (0, 2, 50):
                delta = data[f"dlogp_{age}"]
                assert (
                    delta.shape == valid.shape
                    and np.isfinite(delta).all()
                    and (delta[~valid] == 0).all()
                )
            # The reward parser extracts the move following the first </T> (token 82).
            after_close = np.zeros_like(valid)
            after_close[:, 1:] = np.maximum.accumulate(actions[:, :-1] == 82, axis=1)
            reward = data["rewards"].astype(np.float64)
            assert valid.shape[0] == 8 * len(reward)
            advantage = (
                (reward - reward.mean(1, keepdims=True))
                / (reward.std(1, keepdims=True, ddof=1) + 1e-6)
            ).reshape(-1, 1)
            for age in (0, 2, 50):
                ratio = np.exp(np.clip(data[f"dlogp_{age}"], -20, 20))
                upper = (advantage > 0) & (ratio > 1.2)
                lower = (advantage < 0) & (ratio < 0.8)
                dual = (advantage < 0) & (ratio > 3.0)
                for puzzle, s in [
                    (name, slice(i * 8, i * 8 + 8)) for i, name in enumerate(PUZZLES)
                ] + [("all", slice(None))]:
                    v = valid[s]
                    record = {
                        "precision": precision,
                        "behavior_version": int(data["behavior_version"]),
                        "age": age,
                        "puzzle": puzzle,
                        "wins": int(reward.reshape(-1)[s].sum()),
                        "valid_tokens": int(v.sum()),
                    }
                    for label, sign, active in (
                        ("positive", 1, upper),
                        ("negative", -1, lower),
                    ):
                        eligible = v & (np.sign(advantage[s]) == sign)
                        affected = eligible & active[s]
                        mass = np.abs(advantage[s]) * ratio[s]
                        denom = mass[eligible].sum()
                        record.update(
                            {
                                label + "_tokens": int(eligible.sum()),
                                label + "_rollouts": int(
                                    (np.sign(advantage[s]) == sign).sum()
                                ),
                                label + "_limit_without_stop": int(
                                    (
                                        (np.sign(advantage[s]).ravel() == sign)
                                        & v.all(axis=1)
                                        & (~np.isin(actions[s, -1], [0, 1, 84]))
                                    ).sum()
                                ),
                                label + "_clipped": int(affected.sum()),
                                label + "_clipped_fraction": affected.sum()
                                / eligible.sum()
                                if eligible.any()
                                else None,
                                label + "_coefficient_mass_removed": mass[
                                    affected
                                ].sum()
                                / denom
                                if denom > 0
                                else None,
                            }
                        )
                    post = v & after_close[s]
                    record["after_close_tokens"] = int(post.sum())
                    record["after_close_clipped"] = int(
                        (post & (upper[s] | lower[s])).sum()
                    )
                    record["negative_dual_cap"] = int((v & dual[s]).sum())
                    negative_mass = np.abs(advantage[s]) * ratio[s]
                    negative_total = negative_mass[v & (advantage[s] < 0)].sum()
                    record["negative_dual_coefficient_mass_removed"] = (
                        negative_mass[v & dual[s]].sum() / negative_total
                        if negative_total
                        else None
                    )
                    record["active_ordinary_fraction"] = (
                        (upper[s] | lower[s]) & v
                    ).sum() / v.sum()
                    rows.append(record)
    with (args.out / "signed_clipping.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--collect",
        choices=PRECISIONS,
        help="regenerate one rewarded checkpoint fixture",
    )
    p.add_argument("--cache", type=Path, default=Path("/tmp/forensics_ckpts"))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--threads", type=int, help="CPU threads (published BF16 fixture: 2, NVFP4: 4)"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.collect:
        import torch

        if args.threads is None:
            args.threads = 4 if args.collect == "nvfp4" else 2
        torch.set_num_threads(args.threads)
        collect(args, args.collect)
    else:
        historical(args.out)
        benchmark_ratio_tails(args.out)
        summarize(args)


if __name__ == "__main__":
    main()
