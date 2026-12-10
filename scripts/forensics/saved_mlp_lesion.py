"""Ablate selected layer-0 channels after activation quantization on the actual lag-2 learner."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from fetch import CACHE
from saved_mlp_activity import ORACLE, batch, build, examples, forward_provenance
from policy_probe import divergence
from saved_learner import OUT, read_checkpoint


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--activation", choices=["nvfp4", "bf16"], default="nvfp4")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Trace the selected group's residual-stream perturbation at each depth",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    run, precision, version, state = read_checkpoint(args.checkpoint)
    if precision != "nvfp4":
        raise ValueError("This assay uses the native NVFP4 learner")
    out = OUT / run / f"global_step_{version}"
    cls = pd.read_csv(out / "mlp_channels.csv.gz")
    selected = torch.from_numpy(cls[cls.layer == 0].sort_values("index").joint_50.to_numpy())
    n = int(selected.sum())
    name = f"50m_9.2B_{precision}"
    tok = AutoTokenizer.from_pretrained(CACHE / name / "sft", trust_remote_code=True)
    contexts = examples(tok, CACHE / "data/benchmark")
    model = build(name, precision, args.activation)
    model.load_state_dict(state["model"], strict=True)
    down = model.model.layers[0].mlp.down_proj

    def score():
        scores = []
        hidden = []
        for i in range(0, len(contexts), 4):
            ids, mask, pos = batch(contexts[i : i + 4])
            output = model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=pos,
                use_cache=False,
                output_hidden_states=args.trace,
            )
            scores.append(output.logits[:, -6:].double())
            if args.trace:
                hidden.append([v[mask.bool()].clone() for v in output.hidden_states])
        return torch.cat(scores), [torch.cat(h) for h in zip(*hidden)]

    original, base_hidden = score()
    provenance = forward_provenance()
    crosscheck = OUT.parent / "stage2_policy" / f"{run}_{version}_{args.activation}"
    shards = [crosscheck / f"t_{i}.npz" for i in range(0, len(contexts), 4)]
    if all(shard.exists() for shard in shards):
        reference = []
        for shard in shards:
            with np.load(shard) as data:
                reference.append(torch.from_numpy(data["full"]))
        diff = original.float().log_softmax(-1) - torch.cat(reference)
        provenance.update(
            reference=str(crosscheck), reference_max_abs_error=diff.abs().max().item()
        )
        if diff.count_nonzero():
            raise ValueError(
                "The unperturbed learner disagrees with the saved Stage 2 log probabilities"
            )
    suffix = "" if args.activation == "nvfp4" else "_" + args.activation + "_activation"
    (out / f"layer0_lesion_provenance{suffix}.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    w = ORACLE(down.weight, precision, weight=True)
    ablated = torch.zeros_like(selected)

    def forward(activation):
        quantized = ORACLE(activation, args.activation, weight=False)
        quantized = quantized.masked_fill(ablated, 0)
        return torch.nn.functional.linear(quantized, w)

    down.forward = forward
    masks = {"same_path": ablated, "joint_epsilon": selected}
    for seed in [42, 1729]:
        index = torch.randperm(len(selected), generator=torch.Generator().manual_seed(seed))[:n]
        masks[f"random_{seed}"] = torch.zeros_like(selected).scatter_(0, index, True)
    results = []
    for label, ablated in masks.items():
        changed, hidden = score()
        if label == "same_path" and not torch.equal(original, changed):
            raise ValueError("Unablated intervention path does not match the native logits")
        if args.trace and label == "joint_epsilon":
            layers = []
            for i, (baseline, lesion) in enumerate(zip(base_hidden, hidden)):
                diff = (lesion - baseline).double()
                layer = dict(
                    activation=args.activation,
                    boundary="final_norm" if i == len(hidden) - 1 else f"layer_{i}_input",
                    valid_tokens=baseline.shape[0],
                    relative_l2=(diff.norm() / baseline.double().norm()).item(),
                    identical_token_fraction=(diff == 0).all(1).double().mean().item(),
                )
                layers.append(layer)
            pd.DataFrame(layers).to_csv(out / f"layer0_lesion_depth{suffix}.csv", index=False)
        results.append(
            dict(
                condition=label,
                channels=int(ablated.sum()),
                prefixes=len(contexts),
                positions=original.shape[0] * original.shape[1],
                kl=divergence(original.log_softmax(-1), changed.log_softmax(-1)),
                top1_changes=int((original.argmax(-1) != changed.argmax(-1)).sum()),
                logit_change=(changed - original).norm().item() / original.norm().item(),
            )
        )
    pd.DataFrame(results).to_csv(out / f"layer0_lesion{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
