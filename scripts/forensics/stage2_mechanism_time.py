"""Localize the 50M coverage/repetition tradeoff in learner time and sampler time.

Pass paths containing RUN/train.log with --console-root and --stage1-console-root.
Alternatively use --from-steps with the committed training_steps.csv.gz.
Compact histories come from the repository. Online scores are current-learner
evaluations. Train reward, coverage and NLL are sampled from the behavior policy.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stage2_lag_signals import RESULTS, terminal_history

LAGS = [0, 2, 4, 8, 16, 32, 64]
PRIOR = RESULTS / "forensics/stage2_lag"
COLUMNS = {
    "learner_version": "actor/learner_version",
    "behavior_version": "actor/behavior_version",
    "reward": "critic/score/mean",
    "failed": "training/ref_solve_none_ratio",
    "all_win_fraction": "training/ref_solve_all_ratio",
    "nll": "rollout_corr/rollout_neg_log_prob_mean",
    "ref_kl": "actor/kl_loss",
    "clip": "actor/pg_clipfrac",
    "prompt_min": "prompt_length/min",
    "prompt_max": "prompt_length/max",
    "prompt_mean": "prompt_length/mean",
}
PROMPT = ["prompt_min", "prompt_mean", "prompt_max"]


def load_train(precision, lag, local_root, console_root):
    name = f"50m_{precision}_lag{lag}" if lag else f"50m_9.2B_{precision}"
    local = local_root / name
    console = local if (local / "train.log").is_file() else console_root / name
    records, _ = terminal_history(local, console, 600)
    frame = pd.DataFrame.from_dict(records, orient="index").rename_axis("step")
    frame = frame[list(COLUMNS.values())].rename(
        columns={v: k for k, v in COLUMNS.items()}
    )
    assert np.array_equal(frame.learner_version, frame.index - 1)
    assert np.array_equal(frame.behavior_version, np.maximum(0, frame.index - lag - 1))
    # Binary scores, 16 prompt groups with eight independent draws each.
    frame["wins"] = (128 * frame.pop("reward")).round().astype(int)
    frame["covered"] = 16 - (16 * frame.pop("failed")).round().astype(int)
    frame["all_win_groups"] = (16 * frame.pop("all_win_fraction")).round().astype(int)
    return frame


def summarize(df):
    return {
        "steps": len(df),
        "groups": 16 * len(df),
        "draws": 128 * len(df),
        "wins": int(df.wins.sum()),
        "covered": int(df.covered.sum()),
        "pass1": df.wins.mean() / 128,
        "pass8": df.covered.mean() / 16,
        "repeats": df.wins.sum() / df.covered.sum(),
        "nll": df.nll.mean(),
        "ref_kl": df.ref_kl.mean(),
        "clip": df["clip"].mean(),
    }


def window_record(precision, lag, kind, df):
    return {
        "precision": precision,
        "lag": lag,
        "window": kind,
        "first_step": df.index.min(),
        "last_step": df.index.max(),
        "first_behavior_version": int(df.behavior_version.min()),
        "last_behavior_version": int(df.behavior_version.max()),
        **summarize(df),
    }


def compare(frame, baseline, **labels):
    a, b = map(summarize, (frame, baseline))
    return {
        **labels,
        "steps": len(frame),
        "left_first_step": frame.index.min(),
        "right_first_step": baseline.index.min(),
        "matched_prompt_fingerprint_steps": int(
            (frame[PROMPT].to_numpy() == baseline[PROMPT].to_numpy()).all(axis=1).sum()
        ),
        **{
            key + "_difference": a[key] - b[key]
            for key in ("pass1", "pass8", "repeats", "nll", "ref_kl", "clip")
        },
    }


def compare_clocks(histories):
    records = []
    for precision in ("nvfp4", "bf16"):
        for lag in LAGS[1:]:
            arm, base = histories[precision, lag], histories[precision, 0]
            labels = {"precision": precision, "left_lag": lag, "right_lag": 0}
            for first, last in [(1, 65), (66, 200), (201, 400), (401, 600)] + [
                (i, i + 24) for i in range(201, 601, 25)
            ]:
                records.append(
                    compare(
                        arm.loc[first:last],
                        base.loc[first:last],
                        **labels,
                        clock="update",
                        first=first,
                        last=last,
                    )
                )
            # At update t the lagged arm samples version t-1-lag. Match that version
            # to the version sampled at update t-lag in the lag-zero arm. The prompts
            # now differ. Only behavior-path metrics directly test the pure delay model.
            for first, last in ((1, 64), (65, 200), (201, 400), (401, 535)):
                a = arm.loc[first + lag + 1 : last + lag + 1]
                b = base.loc[first + 1 : last + 1]
                assert np.array_equal(
                    a.behavior_version.to_numpy(), b.behavior_version.to_numpy()
                )
                records.append(
                    compare(
                        a, b, **labels, clock="behavior_version", first=first, last=last
                    )
                )
    return pd.DataFrame(records)


def figure(window, online, output):
    """Synchronized axes per column for a direct cross-precision comparison."""
    colors = plt.get_cmap("viridis")(np.linspace(0.04, 0.9, len(LAGS)))
    fields = [
        ("nll", "Sampled token NLL"),
        ("ref_kl", "Sampled reference KL"),
        ("pass1", "Training reward (%)"),
        ("online", "Online B3–B4 pass@1 (%)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.8), sharex=True, sharey="col")
    for row, precision in enumerate(["nvfp4", "bf16"]):
        for j, (field, title) in enumerate(fields):
            ax = axes[row, j]
            for lag, color in zip(LAGS, colors, strict=True):
                if field == "online":
                    part = online[(online.precision == precision) & (online.lag == lag)]
                    x, y = part.step, part.reward * 100
                else:
                    part = window[
                        (window.precision == precision)
                        & (window.lag == lag)
                        & (window.window == "bin25")
                    ]
                    x = (part.first_step + part.last_step) / 2
                    y = part[field] * (100 if field == "pass1" else 1)
                ax.plot(x, y, color=color, label=str(lag), lw=1.25)
            ax.axvspan(0, 65, color="gray", alpha=0.09, lw=0)
            ax.set_xlim(0, 600)
            ax.set_xticks([0, 200, 400, 600])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.19)
            if row == 0:
                ax.set_title(title, fontsize=10)
            if row == 1:
                ax.set_xlabel("Learner update")
        axes[row, 0].set_ylabel(precision.upper())
    axes[0, 0].legend(
        ncol=7,
        title="Configured policy lag",
        frameon=False,
        bbox_to_anchor=(2.4, 1.76),
        loc="upper center",
    )
    fig.subplots_adjust(top=0.76, wspace=0.26, hspace=0.13)
    fig.savefig(output, bbox_inches="tight", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--console-root", type=Path, default=RESULTS / "stage2_async_lag"
    )
    parser.add_argument(
        "--stage1-console-root", type=Path, default=RESULTS / "stage1_sync_rl"
    )
    parser.add_argument(
        "--out", type=Path, default=RESULTS / "forensics/stage2_mechanism"
    )
    parser.add_argument(
        "--from-steps",
        type=Path,
        help="Reproduce the analysis from archived per-step metrics",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    histories, rows = {}, []
    saved = (
        pd.read_csv(args.from_steps, float_precision="round_trip")
        .set_index(["precision", "lag", "step"])
        .sort_index()
        if args.from_steps
        else None
    )
    for precision in ("nvfp4", "bf16"):
        for lag in LAGS:
            df = (
                saved.loc[precision, lag]
                if saved is not None
                else load_train(
                    precision,
                    lag,
                    RESULTS / ("stage2_async_lag" if lag else "stage1_sync_rl"),
                    args.console_root if lag else args.stage1_console_root,
                )
            )
            assert np.array_equal(df.index, np.arange(1, 601))
            histories[precision, lag] = df
            periods = [("bin25", s, s + 24) for s in range(1, 601, 25)]
            periods += [
                ("sft_sampler", 1, lag + 1),
                ("after_sft_sampler", lag + 2, 600),
                ("first65", 1, 65),
                ("after65", 66, 600),
                ("last100", 501, 600),
            ]
            for kind, start, end in periods:
                rows.append(window_record(precision, lag, kind, df.loc[start:end]))
    if saved is None:
        pd.concat(histories, names=["precision", "lag", "step"]).reset_index().to_csv(
            args.out / "training_steps.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    windows = pd.DataFrame(rows)
    windows.to_csv(args.out / "training_windows.csv", index=False)
    compare_clocks(histories).to_csv(args.out / "clock_alignment.csv", index=False)
    online = pd.read_csv(PRIOR / "online_signals.csv").query(
        "size == '50m' and precision != 'mismatch'"
    )
    assert len(online) == 14 * 13
    figure(windows, online, args.out / "lag_timecourses.png")


if __name__ == "__main__":
    main()
