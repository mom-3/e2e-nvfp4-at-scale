"""Test whether every master parameter of the zero-reward pilot equals pure FP32 AdamW decay."""

import argparse
import json

import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from fetch import CACHE, ROOT
from policy_probe import build, batch, examples, divergence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation", choices=["nvfp4", "bf16"], default="nvfp4")
    activation = parser.parse_args().activation
    torch.set_num_threads(1)
    name = "20m_11B_nvfp4"
    base = CACHE / name
    out = ROOT / "results/forensics"
    start = load_file(base / "sft/model.safetensors")
    end = load_file(base / "chess_pilot/model.safetensors")
    assert start.keys() == end.keys()
    parameters = sum(v.numel() for v in start.values())
    differences = sum(
        int(torch.count_nonzero(v * (1 - 1e-5 * 0.01) != end[k])) for k, v in start.items()
    )
    assert differences == 0
    del start, end
    layers = pd.read_csv(out / "weights" / (name + "_chess_pilot.csv"))
    changed_layers = []
    for row in layers.itertuples():
        changed = round(row.value_change * row.n)
        if changed:
            changed_layers.append(
                dict(layer=row.layer, codes=round(row.flip * row.n), decoded=changed)
            )
    # Independent direct intervention, without loading any after-weights into the model.
    with torch.no_grad():
        model = build(name, "nvfp4", activation)
        tokenizer = AutoTokenizer.from_pretrained(base / "sft", trust_remote_code=True)
        rows = examples(tokenizer, CACHE / "data/benchmark")

        def predict():
            scores = []
            for i in range(0, len(rows), 4):
                ids, mask, pos = batch(rows[i : i + 4])
                scores.append(
                    model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
                    .logits[:, -6:]
                    .log_softmax(-1)
                )
            return torch.cat(scores)

        original = predict()
        for p in model.parameters():
            p.mul_(1 - 1e-5 * 0.01)
        changed = predict()
    result = dict(
        name=name,
        activation=activation,
        parameters=parameters,
        pure_decay_mismatches=differences,
        decoded_change_layers=changed_layers,
        pure_scaling_kl=divergence(original, changed),
        pure_scaling_kl_fp64=divergence(
            original.double().log_softmax(-1), changed.double().log_softmax(-1)
        ),
        pure_scaling_top1_changes=int((original.argmax(-1) != changed.argmax(-1)).sum()),
    )
    filename = (
        "decay_control.json" if activation == "nvfp4" else "decay_control_bf16_activation.json"
    )
    (out / filename).write_text(json.dumps(result, indent=2) + "\n")
