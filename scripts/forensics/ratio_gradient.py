"""Fixed 50M chess pilot batch: compare the actual PPO gradient with its ratio-one diagnostic."""

import json

import torch
from fetch import CACHE, ROOT
from policy_probe import build

OUT = ROOT / "results/forensics"


def run(name):
    torch.set_num_threads(2)
    prec = name.rsplit("_", 1)[1]
    p = CACHE / name / "chess_pilot"
    t = torch.load(p / "rollouts.pt", map_location="cpu", weights_only=True)
    model = build(name, prec, prec)
    model.train()
    seq = t["ids"]
    mask = t["mask"]
    valid = t["response_mask"]
    old = t["old"]
    rew = t["rewards"]
    resp = seq[:, -old.size(1) :]
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    adv = ((rew - rew.mean(1, keepdim=True)) / (rew.std(1, keepdim=True) + 1e-6)).reshape(-1, 1)
    grads = []
    for denominator in ["behavior", "recomputed"]:
        for i in range(0, len(seq), 8):
            sl = slice(i, i + 8)
            pred = model(
                input_ids=seq[sl], attention_mask=mask[sl], position_ids=pos[sl], use_cache=False
            ).logits[:, -old.size(1) - 1 : -1]
            lp = pred.log_softmax(-1).gather(-1, resp[sl, :, None]).squeeze(-1)
            delta = lp - (old[sl] if denominator == "behavior" else lp.detach())
            a = adv[sl]
            ratio = delta.clamp(-20, 20).exp()
            loss = torch.maximum(-ratio * a, -ratio.clamp(0.8, 1.2) * a)
            loss = torch.where(a < 0, torch.minimum(-3 * a, loss), loss)
            (
                (loss * valid[sl]).sum() / (2 * valid[i // 16 * 16 : i // 16 * 16 + 16].sum())
            ).backward()
        params = [(k, v.grad.clone()) for k, v in model.named_parameters() if v.grad is not None]
        grads.append(dict(params))
        model.zero_grad(set_to_none=True)
    a, b = grads
    out = {}
    for group, keys in [
        ("all", list(a)),
        ("projections", [k for k in a if k.endswith("_proj.weight")]),
    ]:
        aa = sum(x.double().square().sum().item() for x in (a[k] for k in keys))
        bb = sum(x.double().square().sum().item() for x in (b[k] for k in keys))
        ab = sum((a[k].double() * b[k]).sum().item() for k in keys)
        out[group] = dict(
            cosine=ab / (aa * bb) ** 0.5,
            norm_ratio=(aa / bb) ** 0.5,
            relative_error=(max(0, aa + bb - 2 * ab) / bb) ** 0.5,
        )
    (OUT / f"ratio_gradient_{name}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        run(name)
