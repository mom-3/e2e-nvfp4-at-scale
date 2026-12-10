"""Measure the layer-0 SwiGLU feed to down_proj on 16 real prefixes for Adam-defined channels."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from fetch import CACHE
from learner_policy import batch, build, examples, projection_precision
from policy_probe import ORACLE
from saved_learner import OUT, read_checkpoint, sha256_file


def forward_provenance():
    module = Path(projection_precision.__file__)
    if CACHE / "s2" not in module.parents:
        raise ValueError("Expected the Stage 2 deployment's projection precision module")
    import transformers

    return dict(
        module=str(module),
        module_sha256=sha256_file(module),
        torch=torch.__version__,
        transformers=transformers.__version__,
        device="cpu",
    )


class Captured(Exception):
    """Stop after recording the first block's MLP product."""


@torch.no_grad()
def activation(model, contexts, mode):
    module = model.model.layers[0].mlp.down_proj
    pre, post = [], []

    def record(_, args):
        x = args[0]
        pre.append(x[valid].float())
        post.append(ORACLE(x, mode, weight=False)[valid].float())
        raise Captured

    handle = module.register_forward_pre_hook(record)
    try:
        for i in range(0, len(contexts), 4):
            ids, mask, pos = batch(contexts[i : i + 4])
            valid = mask.bool()
            try:
                model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
            except Captured:
                pass
    finally:
        handle.remove()
    return torch.cat(pre), torch.cat(post)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run, precision, version, state = read_checkpoint(args.checkpoint)
    name = f"50m_9.2B_{precision}"
    out = OUT / run / f"global_step_{version}"
    (out / "layer0_module.json").write_text(json.dumps(forward_provenance(), indent=2) + "\n")
    cls = pd.read_csv(out / "mlp_channels.csv.gz")
    joint = torch.from_numpy(cls[cls.layer == 0].sort_values("index").joint_50.to_numpy())
    if not joint.any() or joint.all():
        raise ValueError(
            "The checkpoint has no contrasting jointly epsilon-dominated channel group"
        )
    tokenizer = AutoTokenizer.from_pretrained(CACHE / name / "sft", trust_remote_code=True)
    contexts = examples(tokenizer, CACHE / "data/benchmark")
    stages = {}
    for stage in ["pt", "sft"]:
        from_file = load_file(CACHE / name / stage / "model.safetensors")
        stages[stage] = {
            k.removeprefix("_orig_mod."): v for k, v in from_file.items() if ".layers.0.mlp." in k
        }
    stages["learner"] = state["model"]
    weights = []
    for stage, params in stages.items():
        for proj in ["gate", "up", "down"]:
            w = params[f"model.layers.0.mlp.{proj}_proj.weight"]
            if proj == "down":
                w = w.T
            rms = w.double().square().mean(1).sqrt()
            for group, include in [("epsilon", joint), ("other", ~joint)]:
                weights.append(
                    dict(
                        stage=stage,
                        projection=proj,
                        group=group,
                        median_channel_rms=float(rms[include].median()),
                        p10_channel_rms=float(torch.quantile(rms[include], 0.1)),
                        p90_channel_rms=float(torch.quantile(rms[include], 0.9)),
                    )
                )
    pd.DataFrame(weights).to_csv(out / "layer0_group_weights.csv", index=False)
    rows = []
    for activation_mode in ("nvfp4", "bf16"):
        model = build(name, precision, activation_mode)
        for stage in ("sft", "learner"):
            if stage == "learner":
                model.load_state_dict(state["model"], strict=True)
            v, u = activation(model, contexts, activation_mode)
            for k, x in [("before_activation_quant", v), ("after_activation_quant", u)]:
                for group, include in [("epsilon", joint), ("other", ~joint)]:
                    z = x[:, include]
                    rows.append(
                        dict(
                            stage=stage,
                            activation=activation_mode,
                            site=k,
                            group=group,
                            channels=int(include.sum()),
                            tokens=z.shape[0],
                            rms=z.double().square().mean().sqrt().item(),
                            median_channel_rms=z.double().square().mean(0).sqrt().median().item(),
                            zero_fraction=(z == 0).float().mean().item(),
                            entirely_zero_channels=int((z == 0).all(0).sum()),
                            share_total_energy=z.double().square().sum().item()
                            / x.double().square().sum().item(),
                        )
                    )
    pd.DataFrame(rows).to_csv(out / "layer0_group_activity.csv", index=False)
    (out / "layer0_activity_inputs.json").write_text(
        json.dumps([dict(id=r[0], length=len(r[1])) for r in contexts], indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
