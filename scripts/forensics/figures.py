"""Export the data figures referenced by the report."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fetch import ROOT

OUT = ROOT / "results/forensics"
C = {"bf16": "#245c87", "nvfp4": "#b54d26"}
plt.rcParams.update(
    {"font.size": 10, "axes.spines.right": False, "axes.spines.top": False, "savefig.dpi": 165}
)


def main():
    online = pd.read_csv(OUT / "online.csv")
    w = pd.read_csv(OUT / "windows.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for c, b in enumerate(["10m_9.2B", "20m_11B", "50m_9.2B"]):
        for p, color in C.items():
            name = b + "_" + p
            v = online[online.name == name]
            successes = sum(
                (v[f"val-core/test_{tier}/reward/mean@1"] * n).round()
                for tier, n in [("B3", 267), ("B4", 287)]
            )
            axes[0, c].plot(
                v.step,
                100 * successes / 554,
                "o-",
                color=color,
                alpha=0.9,
                ms=3,
                lw=1.4,
                label=p.upper(),
            )
            g = w[w.name == name]
            axes[1, c].plot(g.end_step, g["rollout_corr/kl_k3"], "o-", color=color, ms=3, lw=1.4)
        axes[0, c].set_title(b.replace("_", " · ").replace("m", "M"))
        axes[0, c].set_ylim(0, 17)
        axes[1, c].set_yscale("log")
        axes[1, c].set_ylim(3e-5, 0.075)
        axes[1, c].set_xlabel("GRPO update")
        for ax in axes[:, c]:
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("B3–B4 online pass@1 (%)")
    axes[1, 0].set_ylabel("Behavior–learner k3 (nats/token)\n50-update mean")
    axes[0, 0].legend(frameon=False)
    fig.savefig(OUT / "training.png")
    plt.close(fig)

    measures = [
        ("critic/score/mean", "Train reward"),
        ("rollout_corr/rollout_neg_log_prob_mean", "Policy token NLL (nats)"),
        ("response_length/mean", "Response length (tokens)"),
        ("zero_group", "Zero-advantage groups"),
        ("actor/grad_norm", "Gradient norm"),
        ("actor/kl_loss", "Reference KL loss"),
    ]
    fig, axes = plt.subplots(
        len(measures), 3, figsize=(11, 12), sharex="col", sharey="row", layout="constrained"
    )
    for col, base in enumerate(["10m_9.2B", "20m_11B", "50m_9.2B"]):
        axes[0, col].set_title(base.replace("_", " · ").replace("m", "M"))
        for row, (metric, label) in enumerate(measures):
            ax = axes[row, col]
            if col == 0:
                ax.set_ylabel(label)
            for precision, color in C.items():
                values = w[w.name == base + "_" + precision]
                ax.plot(
                    values.end_step,
                    values[metric],
                    color=color,
                    marker=".",
                    lw=1.5,
                    label=precision.upper(),
                )
            ax.grid(axis="y", alpha=0.2)
        axes[-1, col].set_xlabel("GRPO update")
    axes[0, 0].legend(frameon=False)
    fig.savefig(OUT / "learning_dynamics.png")
    plt.close(fig)

    trace = pd.read_csv(OUT / "activation_trace.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for p, color in C.items():
        sub = trace[
            (trace.activation == p) & (trace.site == "mlp_product") & (trace["where"] == "post")
        ]
        axes[0].plot(
            sub.layer + 1,
            sub.relative_l2,
            "o-",
            color=color,
            ms=4,
            label=p.upper() + " activations",
        )
    axes[0].set(
        yscale="log",
        xlabel="Transformer layer",
        ylabel="Cached vs full relative L2",
        title="50M NVFP4 weights held fixed",
    )
    axes[0].legend(frameon=False)
    for i, (label, w, a) in enumerate(
        [
            ("BF/BF", "bf16", "bf16"),
            ("NV/BF", "nvfp4", "bf16"),
            ("BF/NV", "bf16", "nvfp4"),
            ("NV/NV", "nvfp4", "nvfp4"),
        ]
    ):
        points = []
        for f in sorted(OUT.glob("replay_*.csv")):
            d = pd.read_csv(f)
            points.append(d[(d.weight == w) & (d.activation == a)].kv_to_full.iloc[0])
        axes[1].scatter(
            i + np.linspace(-0.12, 0.12, len(points)),
            points,
            c="#245c87" if a == "bf16" else "#b54d26",
            s=26,
        )
    axes[1].set(
        yscale="log",
        xticks=range(4),
        xticklabels=["BF/BF", "NV/BF", "BF/NV", "NV/NV"],
        xlabel="Weight / activation precision",
        ylabel="KL(cached ‖ full) (nats/token)",
        title="Six frozen SFTs, identical token histories",
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(OUT / "frozen_replay.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, p in zip(axes, ("bf16", "nvfp4")):
        f = OUT / "spectra" / ("50m_9.2B_" + p) / "spectra_chess_pilot.npz"
        if not f.exists():
            continue
        spectra = np.load(f)
        for lab, color, style in [
            ("start", "#717477", ":"),
            ("end", "#302e30", "-"),
            ("chess_pilot/delta", "#245c87", "-"),
            ("chess_pilot/effective_delta", "#b54d26", "-"),
        ]:
            vals = spectra["model.layers.5.mlp.down_proj.weight/" + lab]
            ax.plot(
                np.arange(1, len(vals) + 1),
                vals / vals[0],
                color=color,
                ls=style,
                lw=1.7,
                label={
                    "start": "SFT",
                    "end": "after update",
                    "chess_pilot/delta": "master update",
                    "chess_pilot/effective_delta": "forward-weight update",
                }[lab],
            )
        ax.set(
            yscale="log",
            xlabel="Singular value index",
            title=p.upper() + " · layer 6 down projection",
            ylim=(1e-4, 1.2),
        )
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Singular value / leading singular value")
    axes[0].legend(frameon=False)
    fig.savefig(OUT / "pilot_spectra.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
