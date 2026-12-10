"""Compare two actual same-parent anneals on identical teacher-forced WSD holdout windows."""

import argparse
import hashlib
import math
import statistics
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

from fetch import CACHE
from pretrain_archive_inventory import OUT, rows
from pretrain_transition import Archive

sys.path.insert(0, str(CACHE / "s1"))
from llm_tokens.chess.projection_precision import prepare_training_model


def contexts(shards):
    ids = []
    metadata = []
    rng = np.random.default_rng(123981)
    for shard in shards:
        data = np.load(shard, mmap_mode="r")
        starts = np.sort(rng.choice(len(data) // 257, size=8, replace=False)) * 257
        for start in starts:
            ids.append(data[start : start + 257].astype(np.int64))
        metadata.append(
            dict(
                path=str(shard),
                sha256=hashlib.sha256(shard.read_bytes()).hexdigest(),
                starts=starts.tolist(),
            )
        )
    return torch.from_numpy(np.stack(ids)), metadata


@torch.no_grad()
def evaluate(path, config, ids):
    model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").float()
    state = {k.removeprefix("_orig_mod."): v for k, v in load_file(path).items()}
    model.load_state_dict(state, strict=True)
    del state
    prepare_training_model(model, "nvfp4", "adamw", backward_mode="bf16")
    model.eval()
    out = []
    for seq in ids.split(2):
        out.append(
            model(input_ids=seq[:, :-1], use_cache=False).logits[:, 128:].float().log_softmax(-1)
        )
    return torch.cat(out)


def divergence(p, q):
    return (p.exp() * (p - q)).sum(-1).mean().item()


def paired_window_nll(scores):
    linear = scores["linear"]["per_window_nll"]
    sqrt = scores["1-sqrt"]["per_window_nll"]
    delta = [b - a for a, b in zip(linear, sqrt, strict=True)]
    return dict(
        mean_1sqrt_minus_linear=statistics.mean(delta),
        standard_error=statistics.stdev(delta) / math.sqrt(len(delta)),
        windows_favoring_1sqrt=sum(x < 0 for x in delta),
        total_windows=len(delta),
    )


def main(args):
    torch.set_num_threads(1)
    ids, receipts = contexts([args.shard_dir / f"raw.{n}.npy" for n in (45997, 45998)])
    config = AutoConfig.from_pretrained(CACHE / "50m_0.92B_nvfp4/pt")
    # This CPU transformers version resolves rope_theta separately from newer rope_parameters.
    config.rope_theta = config.rope_parameters["rope_theta"]
    objs = {r["object"]: Archive(r["archive_path"]) for r in rows(OUT / "pretrain_archives.csv")}
    shared = objs["20261208/wsd-pretrain/neon-wsd-50m-nvfp4-4x/final.tar"].model("step_1754")
    sources = {"wsd": shared}
    for name, suffix in [("linear", ""), ("1-sqrt", "_1sqrt")]:
        obj = "20261208/wsd-anneal/50m/50m_0.92B_step_1754" + suffix + "/annealed.tar"
        sources[name] = objs[obj].model("final")
    preds = {}
    scores = {}
    targets = ids[:, 129:]
    for name, path in sources.items():
        p = evaluate(path, config, ids).double()
        preds[name] = p
        target_nll = -p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        scores[name] = dict(
            nll=target_nll.mean().item(),
            per_window_nll=target_nll.mean(-1).tolist(),
            top1=(p.argmax(-1) == targets).double().mean().item(),
        )
        print(name, scores[name]["nll"], flush=True)
    pair = []
    for a, b in [("wsd", "linear"), ("wsd", "1-sqrt"), ("linear", "1-sqrt")]:
        p, q = preds[a], preds[b]
        mix = torch.logaddexp(p, q) - np.log(2)
        pair.append(
            dict(
                a=a,
                b=b,
                kl_a_b=divergence(p, q),
                kl_b_a=divergence(q, p),
                JSD=(divergence(p, mix) + divergence(q, mix)) / 2,
                argmax_disagreement=(p.argmax(-1) != q.argmax(-1)).double().mean().item(),
            )
        )
    result = dict(
        context_length=256,
        discard_first_predictions=128,
        windows=len(ids),
        positions=targets.numel(),
        vocab=config.vocab_size,
        rope_theta=config.rope_theta,
        shards=receipts,
        batch_size=2,
        scores=scores,
        paired_window_nll=paired_window_nll(scores),
        pairs=pair,
    )
    (OUT / "pretrain_schedule_logits.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard-dir", type=Path, default=Path("/tmp/pre2post-audit3"))
    main(ap.parse_args())
