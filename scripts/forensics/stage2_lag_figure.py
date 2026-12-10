"""Plot the diagnostic and the two independently observed factors of B3–B4 pass@1."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/forensics/stage2_lag"


def main():
    signals = pd.read_csv(OUT / "training_signals.csv")
    endpoints = (
        pd.read_csv(OUT / "endpoint_counts.csv").query("tier == 'B34'").set_index("run")
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4), layout="constrained")
    lags = [0, 2, 4, 8, 16, 32, 64]
    for precision, color, marker in [
        ("bf16", "#23557a", "o"),
        ("nvfp4", "#af4e18", "s"),
    ]:
        train = signals.query(
            "size == '50m' and precision == @precision and period == 'all'"
        ).set_index("lag")
        rows = endpoints.loc[[f"50m_{precision}_lag{lag}" for lag in lags]]
        for axis, values in zip(
            axes, [train.loc[lags, "k3"], 100 * rows.pass8, rows.wins_per_covered]
        ):
            axis.plot(
                range(len(lags)),
                values,
                marker=marker,
                color=color,
                label=precision.upper(),
                linewidth=2,
                markersize=5,
            )
    axes[0].set_yscale("log")
    for axis, ylabel in zip(
        axes,
        [
            "Mean behavior→learner k3 (nats/token)",
            "Puzzles solved at least once (%)",
            "Wins per covered puzzle (of 8)",
        ],
    ):
        axis.set(
            xlabel="Policy lag (updates)",
            ylabel=ylabel,
            xticks=range(len(lags)),
            xticklabels=lags,
        )
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.savefig(OUT / "lag_diagnostics.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
