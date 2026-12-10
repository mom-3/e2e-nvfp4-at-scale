"""Frozen SFT/real Stage 2 policies on aligned full and cached chess prefixes."""

import argparse
import csv
import json
import sys

import numpy as np
import torch
from transformers import AutoTokenizer

from fetch import CACHE, ROOT

sys.path.insert(0, str(CACHE / "s2"))
from llm_tokens.chess import projection_precision
from policy_probe import batch, build, examples, replay

OUT = ROOT / "results/forensics/stage2_policy"


def mean_kl(logp, logq):
    return (logp.exp() * (logp - logq)).sum(-1).mean().item()


@torch.no_grad()
def collect(precision, step, activation):
    torch.set_num_threads(1)
    assert (CACHE / "s2") in __import__("pathlib").Path(projection_precision.__file__).parents
    name = "50m_9.2B_" + precision
    run = "50m_" + precision + "_lag2"
    path = CACHE / "stage2_learners" / run / f"global_step_{step}/actor/learner.pt"
    checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert (checkpoint["version"], checkpoint["lag"], checkpoint["precision"]) == (
        step,
        2,
        precision,
    )
    model = build(name, precision, activation)
    tok = AutoTokenizer.from_pretrained(CACHE / name / "sft", trust_remote_code=True)
    rows = examples(tok, CACHE / "data/benchmark")
    dest = OUT / f"{run}_{step}_{activation}"
    dest.mkdir(exist_ok=True, parents=True)
    baseline = OUT / f"{run}_sft_{activation}"
    baseline.mkdir(exist_ok=True, parents=True)
    (dest / "contexts.json").write_text(
        json.dumps([dict(puzzle=i, input_ids=t, target=y) for i, t, y in rows]) + "\n"
    )
    raw = {}
    for tag, state in [
        ("sft", None),
        ("tminus2", checkpoint["snapshots"][step - 2]),
        ("tminus1", checkpoint["snapshots"][step - 1]),
        ("t", checkpoint["model"]),
    ]:
        folder = baseline if tag == "sft" else dest
        if state is not None:
            model.load_state_dict(state, strict=True)
        full = []
        cached = []
        for n in range(0, len(rows), 4):
            f = folder / f"{tag}_{n}.npz"
            if not f.is_file():
                chunk = rows[n : n + 4]
                if tag == "tminus1":
                    ids, mask, pos = batch(chunk)
                    x = (
                        model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
                        .logits[:, -6:]
                        .log_softmax(-1)
                    )
                    y = None
                else:
                    x, y = replay(model, chunk)
                data = {"full": x.cpu().numpy()}
                if y is not None:
                    data["cached"] = y.cpu().numpy()
                with f.with_suffix(".part").open("wb") as handle:
                    np.savez_compressed(handle, **data)
                f.with_suffix(".part").replace(f)
            with np.load(f) as data:
                full.append(torch.from_numpy(data["full"]))
                if "cached" in data:
                    cached.append(torch.from_numpy(data["cached"]))
        raw[tag, "full"] = torch.cat(full).double().log_softmax(-1)
        if cached:
            raw[tag, "cached"] = torch.cat(cached).double().log_softmax(-1)

    records = []
    pairs = [
        ("sft", "full", "t", "full"),
        ("sft", "cached", "t", "cached"),
        ("sft", "cached", "sft", "full"),
        ("t", "cached", "t", "full"),
        ("tminus2", "full", "tminus1", "full"),
        ("tminus1", "full", "t", "full"),
        ("tminus2", "full", "t", "full"),
        ("tminus2", "cached", "t", "full"),
        ("tminus2", "cached", "tminus2", "full"),
        ("tminus2", "cached", "t", "cached"),
    ]
    targets = torch.tensor([r[2] for r in rows])
    for a, ap, b, bp in pairs:
        x, y = raw[a, ap], raw[b, bp]
        xdest = x[torch.arange(len(rows)), -1, targets]
        ydest = y[torch.arange(len(rows)), -1, targets]
        records.append(
            dict(
                old=a,
                old_path=ap,
                new=b,
                new_path=bp,
                kl=mean_kl(x, y),
                reverse_kl=mean_kl(y, x),
                top1_changes=int((x.argmax(-1) != y.argmax(-1)).sum()),
                positions=x.size(0) * x.size(1),
                old_entropy=-(x.exp() * x).sum(-1).mean().item(),
                new_entropy=-(y.exp() * y).sum(-1).mean().item(),
                target_dlogp=(ydest - xdest).mean().item(),
                target_old_logp=xdest.mean().item(),
                target_new_logp=ydest.mean().item(),
            )
        )
    with (dest / "comparisons.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    centered = [
        a - a.mean(-1, keepdim=True) for a in [raw[k, "full"] for k in ("tminus2", "tminus1", "t")]
    ]
    u = (centered[1] - centered[0]).flatten()
    v = (centered[2] - centered[1]).flatten()
    geometry = dict(
        adjacent_logit_step_cosine=float(torch.dot(u, v) / (u.norm() * v.norm())),
        net_over_path=float((u + v).norm() / (u.norm() + v.norm())),
    )
    (dest / "geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")
    print(run, step, activation, geometry, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=["bf16", "nvfp4"])
    parser.add_argument("step", type=int)
    parser.add_argument("--activation", choices=["bf16", "nvfp4"])
    args = parser.parse_args()
    collect(args.precision, args.step, args.activation or args.precision)
