"""Compare the direction of real policy changes when only activation precision changes."""

import csv
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from fetch import ROOT

OUT = ROOT / "results/forensics/stage2_policy"


def scores(root, tag):
    folder = (
        root
        if tag != "sft"
        else root.parent
        / ("_".join(root.name.split("_")[:3]) + "_sft_" + root.name.split("_")[-1])
    )
    pieces = []
    for file in sorted(
        folder.glob(tag + "_*.npz"), key=lambda f: int(f.stem.split("_")[-1])
    ):
        with np.load(file) as data:
            pieces.append(data["full"].astype("float64"))
    if len(pieces) != 4:
        raise ValueError(f"Incomplete frozen scores at {folder}/{tag}")
    logs = np.concatenate(pieces)
    return logs - logsumexp(logs, axis=-1, keepdims=True)


def cosine(x, y, w):
    numerator = (w * x * y).sum()
    return numerator / np.sqrt((w * x * x).sum() * (w * y * y).sum())


def policy_plot(steps):
    figure, axes = plt.subplots(
        1,
        len(steps),
        sharey=True,
        squeeze=False,
        figsize=(5 * len(steps), 4),
        layout="constrained",
    )
    comparisons = [
        ("t", "cached", "t", "full"),
        ("tminus1", "full", "t", "full"),
        ("tminus2", "full", "t", "full"),
        ("sft", "full", "t", "full"),
    ]
    labels = [
        "Cache / full\nsame weights",
        "Last\nupdate",
        "Last two\nupdates",
        "Since\nSFT",
    ]
    for ax, step in zip(axes[0], steps):
        for activation, color in [("nvfp4", "#b54d26"), ("bf16", "#245c87")]:
            path = OUT / f"50m_nvfp4_lag2_{step}_{activation}" / "comparisons.csv"
            with path.open() as file:
                data = {
                    (r["old"], r["old_path"], r["new"], r["new_path"]): float(r["kl"])
                    for r in csv.DictReader(file)
                }
            ax.scatter(
                range(len(labels)),
                [data[key] for key in comparisons],
                color=color,
                label=f"{activation.upper()} activations",
                s=52,
            )
        ax.set(
            yscale="log",
            title=f"Production learner at update {step}",
            xticks=range(len(labels)),
            xticklabels=labels,
        )
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.13)
    axes[0, 0].set_ylabel("Forward KL (nats per predictor position)")
    axes[0, 0].legend(frameon=False)
    figure.savefig(OUT / "activation_precision_kl.png", dpi=160)
    plt.close(figure)


def main():
    rows = []
    puzzle_rows = []
    for native in sorted(OUT.glob("50m_nvfp4_lag2_*_nvfp4")):
        if not (native / "comparisons.csv").is_file():
            continue
        step = int(native.name.split("_")[-2])
        mixed = OUT / f"50m_nvfp4_lag2_{step}_bf16"
        if not (mixed / "comparisons.csv").is_file():
            continue
        contexts = json.loads((native / "contexts.json").read_text())
        assert contexts == json.loads((mixed / "contexts.json").read_text())
        for start, end in [
            ("sft", "t"),
            ("tminus2", "tminus1"),
            ("tminus1", "t"),
            ("tminus2", "t"),
        ]:
            a, b = scores(native, start), scores(native, end)
            c, d = scores(mixed, start), scores(mixed, end)
            u, v = b - a, d - c
            prior = (np.exp(a) + np.exp(c)) / 2
            hu, hv = (
                u - (prior * u).sum(-1, keepdims=True),
                v - (prior * v).sum(-1, keepdims=True),
            )
            dp, dq = np.exp(b) - np.exp(a), np.exp(d) - np.exp(c)
            kl_native = -(np.exp(a) * u).sum(-1).mean(-1)
            kl_mixed = -(np.exp(c) * v).sum(-1).mean(-1)
            jackknife_ratio = (kl_native.sum() - kl_native) / (
                kl_mixed.sum() - kl_mixed
            )
            for context, x, y in zip(contexts, kl_native, kl_mixed):
                puzzle_rows.append(
                    dict(
                        step=step,
                        start=start,
                        end=end,
                        puzzle=context["puzzle"],
                        kl_native=x,
                        kl_bf16_activation=y,
                    )
                )
            rows.append(
                dict(
                    step=step,
                    start=start,
                    end=end,
                    positions=u.shape[0] * u.shape[1],
                    centered_logit_change_cos=cosine(
                        u - u.mean(-1, keepdims=True), v - v.mean(-1, keepdims=True), 1
                    ),
                    probability_change_cos=cosine(dp, dq, 1),
                    common_fisher_change_cos=cosine(hu, hv, prior),
                    fisher_norm_ratio=np.sqrt(
                        (prior * hu**2).sum() / (prior * hv**2).sum()
                    ),
                    probability_norm_ratio=np.linalg.norm(dp) / np.linalg.norm(dq),
                    puzzles=len(contexts),
                    puzzles_with_larger_native_kl=int(sum(kl_native > kl_mixed)),
                    min_leave_one_puzzle_out_kl_ratio=jackknife_ratio.min(),
                    max_leave_one_puzzle_out_kl_ratio=jackknife_ratio.max(),
                )
            )
    for name, records in [
        ("activation_concordance", rows),
        ("activation_puzzle_kl", puzzle_rows),
    ]:
        if not records:
            continue
        with (OUT / f"{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    if rows:
        policy_plot(sorted({row["step"] for row in rows}))


if __name__ == "__main__":
    main()
