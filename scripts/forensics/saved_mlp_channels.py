"""Locate persistent small Adam second moments in the shared SwiGLU channel dimension."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from fetch import CACHE
from saved_learner import OUT, full_parameter_set, read_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--compare-step", type=int, help="Compare channel membership with a previous output"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    run, precision, version, state = read_checkpoint(args.checkpoint)
    parent = CACHE / f"50m_9.2B_{precision}" / "sft"
    start = load_file(parent / "model.safetensors")
    names = full_parameter_set(
        state["model"],
        start,
        json.loads((parent / "config.json").read_text())["tie_word_embeddings"],
    )
    (group,) = state["optimizer"]["param_groups"]
    moments = {
        k: state["optimizer"]["state"][i] for k, i in zip(names, group["params"], strict=True)
    }
    epsilon = group["eps"]
    rows = []
    for layer in range(12):
        channels = pd.DataFrame({"index": np.arange(1536), "layer": layer})
        for projection in ["gate", "up", "down"]:
            name = f"model.layers.{layer}.mlp.{projection}_proj.weight"
            v = moments[name]["exp_avg_sq"]
            m = moments[name]["exp_avg"]
            weight = state["model"][name]
            before = start[name]
            if projection == "down":
                v, weight, before = v.T, weight.T, before.T
                m = m.T
            assert v.shape[0] == 1536
            rms = (v / (1 - group["betas"][1] ** version)).sqrt()
            mhat = m.double() / (1 - group["betas"][0] ** version)
            original = mhat / (rms.double() + epsilon)
            counterfactual = mhat / (rms.double() + epsilon / 10)
            channels[f"{projection}_original_adaptive2"] = original.square().sum(1).numpy()
            channels[f"{projection}_eps10_adaptive2"] = counterfactual.square().sum(1).numpy()
            channels[f"{projection}_eps10_difference2"] = (
                (counterfactual - original).square().sum(1).numpy()
            )
            channels[f"{projection}_epsilon_frac"] = (rms <= epsilon).float().mean(1).numpy()
            channels[f"{projection}_grad_rms"] = rms.double().square().mean(1).sqrt().numpy()
            channels[f"{projection}_relative_motion"] = (
                (weight - before).double().norm(dim=1) / before.double().norm(dim=1)
            ).numpy()
        for threshold in [0.5, 0.9]:
            channels[f"joint_{int(100 * threshold)}"] = (
                channels[[f"{k}_epsilon_frac" for k in ["gate", "up", "down"]]] >= threshold
            ).all(axis=1)
        rows.append(channels)
    frame = pd.concat(rows)
    out = OUT / run / f"global_step_{version}"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        out / "mlp_channels.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    stats = dict(
        run=run,
        version=version,
        channels=len(frame),
        epsilon=epsilon,
        joint_majority=int(frame.joint_50.sum()),
        joint_90pct=int(frame.joint_90.sum()),
    )
    for proj in ["gate", "up", "down"]:
        eps = frame[f"{proj}_epsilon_frac"]
        movement = frame[f"{proj}_relative_motion"]
        stats[proj] = dict(
            majority_channels=int((eps >= 0.5).sum()),
            nine_tenths_channels=int((eps >= 0.9).sum()),
            share_of_epsilon_in_majority=float(eps[eps >= 0.5].sum() / eps.sum())
            if eps.sum()
            else None,
            median_relative_motion_majority=float(movement[eps >= 0.5].median())
            if (eps >= 0.5).any()
            else None,
            median_relative_motion_other=float(movement[eps < 0.5].median()),
        )
    stats["joint_majority_by_layer"] = frame.groupby("layer").joint_50.sum().to_dict()
    if args.compare_step is not None:
        earlier = out.parent / f"global_step_{args.compare_step}" / "mlp_channels.csv.gz"
        first = pd.read_csv(earlier).set_index(["layer", "index"]).joint_50
        last = frame.set_index(["layer", "index"]).joint_50
        if not first.index.equals(last.index) or args.compare_step >= version:
            raise ValueError(
                "Channel comparison requires matching indices in an earlier checkpoint"
            )
        union = int((first | last).sum())
        intersection = int((first & last).sum())
        stats["overlap"] = dict(
            earlier=args.compare_step,
            earlier_channels=int(first.sum()),
            later_channels=int(last.sum()),
            union=union,
            intersection=intersection,
            jaccard=intersection / union if union else None,
        )
    controls = []
    for label, subset in [
        ("all_MLP", frame),
        ("layer0_joint_majority", frame[(frame.layer == 0) & frame.joint_50]),
        ("layer0_other", frame[(frame.layer == 0) & ~frame.joint_50]),
    ]:
        if not len(subset):
            continue

        def total(column):
            return float(subset[[f"{k}_{column}" for k in ["gate", "up", "down"]]].to_numpy().sum())

        old = total("original_adaptive2")
        new = total("eps10_adaptive2")
        delta = total("eps10_difference2")
        controls.append(
            dict(
                group=label,
                channels=len(subset),
                epsilon_before=epsilon,
                epsilon_after=epsilon / 10,
                new_old_adaptive_norm=(new / old) ** 0.5,
                relative_change=(delta / old) ** 0.5,
                cosine=(old + new - delta) / (2 * (old * new) ** 0.5),
            )
        )
    pd.DataFrame(controls).to_csv(out / "adam_epsilon_control.csv", index=False)
    (out / "mlp_channel_summary.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
