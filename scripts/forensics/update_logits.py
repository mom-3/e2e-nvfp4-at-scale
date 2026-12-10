"""Isolate the function-space effects of a measured chess update on held-out prefixes."""

import argparse

import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from policy_probe import CACHE, OUT, PRIMARY, batch, build, divergence, examples


@torch.no_grad()
def run(name):
    native = name.rsplit("_", 1)[1]
    model = build(name, native, native)
    tokenizer = AutoTokenizer.from_pretrained(CACHE / name / "sft", trust_remote_code=True)
    contexts = examples(tokenizer, CACHE / "data/benchmark")
    if name.startswith("50m"):
        # A balanced four-puzzle subset for the larger, slower CPU model.
        contexts = [contexts[i] for i in (0, 1, 4, 5)]
    params = dict(model.named_parameters())
    others = {key: p.clone() for key, p in params.items() if not key.endswith("_proj.weight")}
    after = load_file(CACHE / name / "chess_pilot/model.safetensors")
    assert params.keys() == after.keys()
    outputs = {}
    # This order touches the large projection tensors once and retains their eager caches.
    for mode in ("start", "other", "all", "projections"):
        if mode == "other":
            for key in others:
                params[key].copy_(after[key])
        elif mode == "all":
            for key, p in params.items():
                if key not in others:
                    p.copy_(after[key])
        elif mode == "projections":
            for key, original in others.items():
                params[key].copy_(original)
        batches = []
        for i in range(0, len(contexts), 4):
            ids, mask, pos = batch(contexts[i : i + 4])
            batches.append(
                model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
                .logits[:, -6:]
                .float()
            )
        outputs[mode] = torch.cat(batches)
    base = outputs["start"]
    delta = {key: (v - base).double() for key, v in outputs.items()}
    delta = {key: d - d.mean(-1, keepdim=True) for key, d in delta.items()}
    all_norm = delta["all"].norm().item()
    score = []
    for mode in ("projections", "other", "all"):
        d = delta[mode]
        denom = d.norm().item() * all_norm
        score.append(
            dict(
                name=name,
                predictor_positions=base.shape[0] * base.shape[1],
                subset=mode,
                base_to_new_kl=divergence(base.log_softmax(-1), outputs[mode].log_softmax(-1)),
                centered_logit_delta_norm=d.norm().item(),
                fraction_of_full_norm=d.norm().item() / all_norm if all_norm else None,
                cosine_with_full=(d * delta["all"]).sum().item() / denom if denom else None,
                top1_changes=int((base.argmax(-1) != outputs[mode].argmax(-1)).sum()),
                interaction_over_full=(delta["all"] - delta["projections"] - delta["other"])
                .norm()
                .item()
                / all_norm
                if all_norm
                else None,
            )
        )
    return score


if __name__ == "__main__":
    defaults = [prefix + "_" + precision for prefix in PRIMARY for precision in ("bf16", "nvfp4")]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", nargs="+", default=defaults)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name in args.names:
        rows = run(name)
        pd.DataFrame(rows).to_csv(OUT / f"update_logits_{name}.csv", index=False)
        print(name, flush=True)
