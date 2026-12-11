"""Take paired PPO/TIS AdamW steps on a frozen historical NVFP4 SFT reward replay.

Training uses the four archived eight-draw Stage 1 groups. After each independent
step, score the last two teacher-supplied decisions on 16 fixed B3/B4 test prefixes.
The exact conditional suffix probabilities measure policy change on these states.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fetch import CACHE, ROOT
from policy_probe import replay
from stage2_lag_replay import SCORES

DIAGNOSTICS = ROOT / "scripts/kl_root_cause"
sys.path.insert(0, str(DIAGNOSTICS))
from gradient import clipped_loss, compare_vectors
from stage1_source import stage1_projection


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    batches = [replay(model, rows[i : i + 4]) for i in range(0, len(rows), 4)]
    return {
        k: torch.cat(parts)[:, -2:].double().log_softmax(-1)
        for k, parts in zip(("full", "cached"), zip(*batches), strict=True)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/forensics/tis_scrutiny/first_step.json"
    )
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    name = "50m_9.2B_nvfp4"
    fixture = DIAGNOSTICS / "fixtures" / (name + ".npz")
    with np.load(fixture, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        ids, mask = [torch.from_numpy(data[k]).long() for k in ("ids", "mask")]
        valid = torch.from_numpy(data["response_mask"]).bool()
        old, rewards = [torch.from_numpy(data[k]).float() for k in ("old", "rewards")]
    checkpoint = args.cache / name / "sft"
    for file, key in (("model.safetensors", "checkpoint_sha256"), ("config.json", "config_sha256")):
        assert hashlib.sha256((checkpoint / file).read_bytes()).hexdigest() == meta[key]
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    response = ids[:, -valid.shape[1] :]
    advantages = (
        (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-6)
    ).view(-1, 1)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    stage1_projection().prepare_training_model(model, "nvfp4", "adamw")
    params = list(model.parameters())
    original = [p.detach().clone() for p in params]
    grads = {k: [torch.zeros_like(p) for p in params] for k in ("PPO", "TIS2")}
    contexts = json.loads((SCORES / "50m_nvfp4_lag2_350_nvfp4/contexts.json").read_text())
    rows = [(r["puzzle"], r["input_ids"], r["target"]) for r in contexts]
    assert not ({r[0] for r in rows} & set(meta["puzzles"]))
    targets = torch.tensor([[row[1][-1], row[2]] for row in rows])
    baseline = evaluate(model, rows)
    model.train()
    for start in range(0, len(ids), 8):
        s = slice(start, start + 8)
        if not advantages[s].any():
            continue
        bucket_start = start // 16 * 16
        denominator = (len(ids) // 16) * valid[bucket_start : bucket_start + 16].sum()
        logits = model(
            input_ids=ids[s], attention_mask=mask[s], position_ids=positions[s], use_cache=False
        ).logits
        lp = (
            logits[:, -valid.shape[1] - 1 : -1]
            .log_softmax(-1)
            .gather(-1, response[s, :, None])
            .squeeze(-1)
        )
        ppo, _ = clipped_loss(lp, old[s], advantages[s])
        ratio = (lp.detach() - old[s]).clamp(max=np.log(2)).exp()
        for k, token_loss in (("PPO", ppo), ("TIS2", -advantages[s] * ratio * lp)):
            loss = (token_loss * valid[s]).sum() / denominator
            derivatives = torch.autograd.grad(loss, params, retain_graph=k == "PPO")
            for g, d in zip(grads[k], derivatives, strict=True):
                g.add_(d)
        del derivatives, loss, logits, lp, ppo, token_loss
    steps = {}
    out = dict(
        checkpoint_sha256=meta["checkpoint_sha256"],
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        threads=args.threads,
        rewards_by_group=rewards.sum(1).tolist(),
        valid_tokens=int(valid.sum()),
        train_puzzle_ids=meta["puzzles"],
        eval_puzzle_ids=[row[0] for row in rows],
        arms={},
    )
    for k in grads:
        with torch.no_grad():
            for p, before, g in zip(params, original, grads[k], strict=True):
                p.copy_(before)
                p.grad = g.clone()
        optimizer = torch.optim.AdamW(
            params, lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, foreach=False
        )
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        del optimizer
        steps[k] = [p.detach() - w for p, w in zip(params, original, strict=True)]
        after = evaluate(model, rows)
        out["arms"][k] = {}
        for path in after:
            b, a = baseline[path], after[path]

            def suffix_prob(logps):
                return logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(1).exp()

            pb, pa = suffix_prob(b), suffix_prob(a)
            out["arms"][k][path] = dict(
                mean_kl_before_after=(b.exp() * (b - a)).sum(-1).mean().item(),
                suffix_before=pb.mean().item(),
                suffix_after=pa.mean().item(),
                mean_delta=(pa - pb).mean().item(),
                deltas=(pa - pb).tolist(),
            )

    def pair(vectors):
        d = compare_vectors(vectors["TIS2"], vectors["PPO"])
        return dict(
            norm_TIS2=d["behavior_norm"],
            norm_PPO=d["counterfactual_norm"],
            relative_difference_to_PPO=d["relative_l2_change"],
            cosine=d["cosine"],
        )

    out.update(raw_gradient=pair(grads), adamw_step=pair(steps))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
