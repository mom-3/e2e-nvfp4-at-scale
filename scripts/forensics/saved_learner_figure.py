"""Plot cumulative, 50-step and single-step geometry of two real lag-2 learners."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fetch import ROOT

OUT = ROOT / "results/forensics/stage2_learners"


def read(run, end):
    base = OUT / run / f"global_step_{end}"
    steps = pd.read_csv(base / "transitions.csv").set_index("start")
    window = base / f"interval_from_{end - 50}"
    if window.exists():
        middle = pd.read_csv(window / "transitions.csv").set_index("start")
        steps = pd.concat([steps[~steps.index.isin(middle.index)], middle])
    return base, steps


def plot_lesion(step):
    folder = OUT / "50m_nvfp4_lag2" / f"global_step_{step}"
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    for suffix, label, color in [
        ("", "NVFP4 activations", "#b54d26"),
        ("_bf16_activation", "BF16 activations", "#245c87"),
    ]:
        data = pd.read_csv(folder / f"layer0_lesion_depth{suffix}.csv").iloc[1:]
        x = np.arange(1, len(data) + 1)
        axes[0].plot(x, data.relative_l2, "o-", ms=3, color=color, label=label)
        axes[1].plot(x, 100 * data.identical_token_fraction, "o-", ms=3, color=color)
    axes[0].set(yscale="log", ylabel="Relative residual-stream perturbation")
    axes[1].set(ylabel="Bit-identical token vectors (%)", ylim=(-2, 55))
    for ax in axes:
        ax.set(xticks=[1, 3, 5, 7, 9, 11, 12], xticklabels=["1", "3", "5", "7", "9", "11", "Final"])
        ax.set_xlabel("Transformer layer input or final normalized state")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.savefig(folder / "layer0_lesion_depth.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nv-step", type=int, required=True)
    parser.add_argument("--bf-step", type=int, required=True)
    parser.add_argument(
        "--mlp-step", type=int, help="Also plot a saved NV learner channel-lesion trace"
    )
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4), layout="constrained")
    geometries = [
        (precision, step, color, *read(f"50m_{precision}_lag2", step))
        for precision, step, color in [
            ("bf16", args.bf_step, "#245c87"),
            ("nvfp4", args.nv_step, "#b54d26"),
        ]
    ]
    has_middle = all(step - 50 in data.index for _, step, _, _, data in geometries)
    ticks = ["Last step", "Last 50", "Since SFT"] if has_middle else ["Last step", "Since SFT"]
    index = np.arange(len(ticks))
    table = []
    for precision, step, color, folder, data in geometries:
        data = data.loc[[step - 1, step - 50, 0] if has_middle else [step - 1, 0]]
        name = f"{precision.upper()} (step {step})"
        axes[0].plot(index, data.amp, "o-", color=color, label=name)
        axes[1].plot(index, data.cos, "o-", color=color)
        axes[2].plot(index, data.er_d, "x--", color=color, label=name + " master")
        axes[2].plot(index, data.er_eff, "o-", color=color, label=name + " forward")
        quartiles = [[], [], []]
        for start in data.index:
            window = folder / f"interval_from_{start}"
            layer_file = f"layers_{start}_to_{step}.csv"
            layer = pd.read_csv((window if (window / layer_file).exists() else folder) / layer_file)
            entry = dict(
                precision=precision,
                start=start,
                end=step,
                total_elements=int(layer.n.sum()),
                rms_update_over_rms_nv_gap=np.sqrt(layer.d2.sum() / layer.gap2.sum()),
                median_layer_median_update_over_nv_gap=layer.relative_gap_median.median(),
                coordinates_ge_nv_gap=round(np.dot(layer.n, layer.above_gap)),
                amplification=data.loc[start, "amp"],
                cosine=data.loc[start, "cos"],
                master_rank_fraction=data.loc[start, "er_d"],
                forward_rank_fraction=data.loc[start, "er_eff"],
            )
            for j, vector in enumerate(
                [
                    np.sqrt(layer.actual2 / layer.d2),
                    layer.actual_dot / np.sqrt(layer.actual2 * layer.d2),
                    layer.effective_delta_effective / layer.dim,
                ]
            ):
                q25, q75 = vector.quantile([0.25, 0.75]).to_numpy()
                quartiles[j].append((q25, q75))
                metric = ["amplification", "cosine", "forward_rank_fraction"][j]
                entry[f"{metric}_q25"] = q25
                entry[f"{metric}_q75"] = q75
            table.append(entry)
        for ax, points in zip(axes, quartiles):
            low, high = np.array(points).T
            ax.fill_between(index, low, high, color=color, alpha=0.13, linewidth=0)
    for ax in axes:
        ax.set_xticks(index, ticks)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(ylabel="Forward-weight Δ norm / master Δ norm", yscale="log")
    axes[1].set(ylabel="Cosine of master and forward-weight Δ", ylim=(0, 1))
    axes[2].set(ylabel="Median effective rank / matrix dimension", ylim=(0, 1))
    axes[0].legend(frameon=False)
    axes[2].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / f"geometry_nv{args.nv_step}_bf{args.bf_step}.png", dpi=165)
    pd.DataFrame(table).to_csv(OUT / f"geometry_nv{args.nv_step}_bf{args.bf_step}.csv", index=False)
    plt.close(fig)
    if args.mlp_step is not None:
        plot_lesion(args.mlp_step)


if __name__ == "__main__":
    main()
