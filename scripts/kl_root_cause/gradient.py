"""Compare the two PPO denominators on identical sampled actions and binary rewards.

The bundled NPZ files are lossless, pickle-free copies of four CPU rollout
batches. Each starts from its named Stage 1 SFT. The four training puzzles
are the first four rows without an opponent reply among the first 100 rows
of rl-train.parquet. Transformers 4.51.3 generated eight samples per puzzle
with seed 42, dynamic KV, temperature 1, top_k 0, top_p 1, stopping on EOS
or <call_env> (limit 256). The deployed multi-turn chess reward scored each
response. Fixtures embed source and SFT hashes, puzzle IDs and policy scores.

By default use the first complete eight-rollout group, including every valid
action and its terminal outcome. Remove the group's common left-padding columns
while preserving all logical positions. --all-groups preserves the original
pilot's 32 rows, including their padding and 16-trajectory normalization.
The detached recompute counterfactual keeps actions sampled by the cached policy.
Its ratio of one isolates the gradient contribution of the denominator choice.
The first-step AdamW comparison uses the policy term. The entropy coefficient
is zero and a reference scored by the identical frozen dense path has zero
low-variance KL gradient at initialization.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from stage1_source import stage1_projection

HERE = Path(__file__).resolve().parent
NAMES = [f"{size}_9.2B_{precision}" for size in ("50m", "10m") for precision in ("nvfp4", "bf16")]


def compare_vectors(a, b):
    aa = bb = ab = 0.0
    for x, y in zip(a, b, strict=True):
        x = x.double().reshape(-1)
        y = y.double().reshape(-1)
        aa += torch.dot(x, x).item()
        bb += torch.dot(y, y).item()
        ab += torch.dot(x, y).item()
    return {
        "behavior_norm": math.sqrt(aa),
        "counterfactual_norm": math.sqrt(bb),
        "cosine": ab / math.sqrt(aa * bb),
        "relative_l2_change": math.sqrt(max(0, aa + bb - 2 * ab) / bb),
    }


def clipped_loss(log_prob, old, advantage):
    ratio = (log_prob - old).clamp(-20, 20).exp()
    raw = -ratio * advantage
    clipped = -ratio.clamp(0.8, 1.2) * advantage
    upper = torch.maximum(raw, clipped)
    return torch.where(advantage < 0, torch.minimum(upper, -3 * advantage), upper), clipped > raw


def first_adam_step(param, grad, clip):
    # AdamW has independent state per parameter. Apply the whole-model norm clip
    # before iterating so these tensor-wise steps equal a single CPU AdamW step.
    fresh = torch.nn.Parameter(param.detach().clone())
    fresh.grad = grad * clip
    optimizer = torch.optim.AdamW([fresh], lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    optimizer.step()
    return fresh.detach() - param.detach()


def run(name, checkpoint_root, precision, all_groups):
    path = HERE / "fixtures" / f"{name}.npz"
    checkpoint = checkpoint_root / name / "sft"
    with np.load(path, allow_pickle=False) as batch:
        meta = json.loads(batch["metadata"].item())
        assert meta["name"] == name
        ids = torch.from_numpy(batch["ids"]).long()
        mask = torch.from_numpy(batch["mask"]).long()
        valid = torch.from_numpy(batch["response_mask"])
        rewards = torch.from_numpy(batch["rewards"]).float()
        behavior_lp = torch.from_numpy(batch["old"])
    if not all_groups:
        ids, mask = ids[:8], mask[:8]
        valid, behavior_lp, rewards = valid[:8], behavior_lp[:8], rewards[:1]
        first_column = int(torch.where(mask.any(0))[0][0])
        ids, mask = ids[:, first_column:], mask[:, first_column:]
    for f, key in (("model.safetensors", "checkpoint_sha256"), ("config.json", "config_sha256")):
        if hashlib.sha256((checkpoint / f).read_bytes()).hexdigest() != meta[key]:
            raise ValueError(f"{name}: {f} SHA-256 mismatch")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    precision.prepare_training_model(model, name.rsplit("_", 1)[1], "adamw")
    model.train()
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    responses = ids[:, -behavior_lp.shape[1] :]
    assert len(ids) == 8 * len(rewards) and rewards.shape[1] == 8
    advantage = ((rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-6)).view(
        -1, 1
    )
    params = list(model.parameters())
    grads = [[torch.zeros_like(p) for p in params] for _ in range(2)]
    clipped, counter_clipped, deltas = [], [], []
    for start in range(0, len(ids), 8):
        s = slice(start, start + 8)
        group = slice(start // 16 * 16, start // 16 * 16 + 16)
        pred = model(input_ids=ids[s], attention_mask=mask[s], position_ids=positions[s], use_cache=False)
        logits = pred.logits[:, -responses.shape[1] - 1 : -1]
        lp = logits.log_softmax(-1).gather(-1, responses[s].unsqueeze(-1)).squeeze(-1)
        deltas.append((lp.detach() - behavior_lp[s])[valid[s]])
        for i, denominator in enumerate((behavior_lp[s], lp.detach())):
            token_loss, clip = clipped_loss(lp, denominator, advantage[s])
            # Equal weight for the original 16-row token means, or the selected group alone.
            loss = (token_loss * valid[s]).sum() / (math.ceil(len(ids) / 16) * valid[group].sum())
            derivative = torch.autograd.grad(loss, params, retain_graph=(i == 0))
            for output, grad in zip(grads[i], derivative, strict=True):
                output.add_(grad)
            (clipped if i == 0 else counter_clipped).append(clip[valid[s]])
        del pred, logits, lp, derivative, loss, token_loss
    d = torch.cat(deltas).double()
    pg = compare_vectors(*grads)
    scales = [min(1.0, 1.0 / (pg[key] + 1e-6)) for key in ("behavior_norm", "counterfactual_norm")]
    steps = [
        [first_adam_step(p, g, scale) for p, g in zip(params, grad, strict=True)]
        for grad, scale in zip(grads, scales, strict=True)
    ]
    adam = compare_vectors(*steps)
    return {
        "name": name,
        "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "puzzles": len(rewards),
        "policy_tokens": int(valid.sum()),
        "rewarded_draws": int(rewards.sum()),
        "informative_groups": int(((rewards.mean(1) > 0) & (rewards.mean(1) < 1)).sum()),
        "k3": (d.expm1() - d).mean().item(),
        "behavior_clip_fraction": torch.cat(clipped).double().mean().item(),
        "counterfactual_clip_fraction": torch.cat(counter_clipped).double().mean().item(),
        **{"gradient_" + key: value for key, value in pg.items()},
        **{"adamw_step_" + key: value for key, value in adam.items()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint-root", required=True, type=Path, help="root with <name>/sft/model.safetensors"
    )
    ap.add_argument("--names", nargs="+", choices=NAMES, default=NAMES)
    ap.add_argument("--all-groups", action="store_true", help="score all four puzzle groups")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    torch.set_num_threads(2)
    precision = stage1_projection()
    with args.output.open("w", newline="") as file:
        writer = None
        for name in args.names:
            row = run(name, args.checkpoint_root, precision, args.all_groups)
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(
                name,
                "gradient cosine",
                row["gradient_cosine"],
                "AdamW cosine",
                row["adamw_step_cosine"],
                flush=True,
            )


if __name__ == "__main__":
    main()
