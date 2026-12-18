"""Render recovered-learner measurements into the forensic report and its spectrum figure."""

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fetch import ROOT

OUT = ROOT / "results/forensics"
TABLES = {}


def table(key, columns, rows):
    def pretty(x):
        if isinstance(x, (float, np.floating)):
            return f"{x:.4g}" if np.isfinite(x) else "—"
        return str(x)

    TABLES[key] = "\n".join(
        "| " + " | ".join(pretty(x) for x in row) + " |"
        for row in [columns, ["---"] * len(columns), *rows]
    )


def main():
    rows = []
    spectral_rows = []
    intervals = {}
    ring = []
    blocks = []
    families = {}
    latest = {}
    for run in sorted((OUT / "stage2_learners").glob("50m_*_lag2")):
        prec = run.name.split("_")[1].upper()
        checkpoints = sorted(
            run.glob("global_step_*"), key=lambda p: int(p.name.split("_")[-1])
        )
        for folder in checkpoints:
            paths = [
                folder / "transitions.csv",
                *folder.glob("interval_from_*/transitions.csv"),
            ]
            for f in paths:
                if not f.exists():
                    continue
                d = pd.read_csv(f)
                for r in d.itertuples():
                    key = (prec, r.start, r.end)
                    if key in intervals:
                        if not np.allclose(
                            intervals[key], [r.delta, r.native_delta, r.cos]
                        ):
                            raise ValueError(f"Conflicting measurements for {key}")
                        continue
                    intervals[key] = [r.delta, r.native_delta, r.cos]
                    spectral_rows.append(
                        [
                            prec,
                            f"{r.start}→{r.end}",
                            r.sr_d,
                            r.sr_eff,
                            r.tail,
                            r.eff_tail,
                        ]
                    )
                    rows.append(
                        [
                            prec,
                            f"{r.start}→{r.end}",
                            r.delta,
                            r.native_delta,
                            r.d_over_err,
                            100 * r.flip,
                            100 * r.actual_change,
                            r.amp,
                            r.cos,
                            r.er_d,
                            r.er_eff,
                        ]
                    )
            if not (folder / "transitions.csv").exists():
                continue
            inventory = json.loads((folder / "inventory.json").read_text())
            v = inventory["version"]
            stats = json.loads((folder / "late_steps.json").read_text())
            opt = pd.read_csv(folder / "optimizer_summary.csv").iloc[-1]
            ring.append(
                [
                    prec,
                    v,
                    stats["master_step_cos"],
                    stats["native_step_cos"],
                    f"{stats['native_first']:,} / {stats['native_second']:,}",
                    f"{stats['native_revert']:,} / {stats['native_both']:,}",
                    opt.preconditioned_moment_rms,
                    100 * opt.epsilon_dominated_frac,
                    100 * opt.master_still_frac,
                    100 * opt.replay_bitwise_match,
                ]
            )
            latest[prec] = folder
        folder = latest[prec]
        r = pd.read_csv(folder / "transitions.csv").query("start == 0").iloc[0]
        blocks.append(
            [
                prec,
                int(r.end),
                r.master_norm_before,
                r.master_norm_after,
                r.nv_error_before,
                r.nv_error_after,
                r.pre_snr,
                r.snr,
                100 * r.scale_flip,
                100 * r.under,
                100 * r.top,
                r.er_w,
                r.sr_w,
            ]
        )
        families[prec] = (
            pd.read_csv(folder / "families.csv")
            .query("start == 0")
            .set_index("projection")
        )
    table(
        "saved_weights",
        [
            "precision",
            "updates",
            "‖Δmaster‖",
            "‖Δnative‖",
            "Δmaster / initial NV error",
            "FP4 codes changed %",
            "native values changed %",
            "native/master norm",
            "cosine",
            "erank master / d",
            "erank native / d",
        ],
        rows,
    )
    table(
        "saved_spectral",
        [
            "precision",
            "updates",
            "stable rank master / d",
            "stable rank native / d",
            "lower-half energy, master",
            "lower-half energy, native",
        ],
        spectral_rows,
    )
    table(
        "saved_steps",
        [
            "precision",
            "step",
            "consecutive master cosine",
            "consecutive native cosine",
            "native changes, first / second",
            "returned to initial / changed twice",
            "Adam normalized first moment RMS",
            "√v̂ ≤ ε %",
            "unchanged masters %",
            "Adam replay exact %",
        ],
        ring,
    )
    table(
        "saved_blocks",
        [
            "precision",
            "step",
            "SFT ‖W‖",
            "RL ‖W‖",
            "SFT NV error",
            "RL NV error",
            "SFT SNR",
            "RL SNR",
            "E4 scale change %",
            "zero scale %",
            "top code %",
            "RL erank(W)/d",
            "RL stable(W)/d",
        ],
        blocks,
    )
    if len(families) == 2:
        family_rows = []
        for n in [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]:
            a, b = families["BF16"].loc[n], families["NVFP4"].loc[n]
            family_rows.append(
                [
                    n,
                    100 * a.d_over_w,
                    100 * b.d_over_w,
                    100 * b.flip,
                    a.cos,
                    b.cos,
                    a.er_eff,
                    b.er_eff,
                    a.eff_tail,
                    b.eff_tail,
                ]
            )
        table(
            "saved_families",
            [
                "projection",
                "BF Δ/W %",
                "NV Δ/W %",
                "NV signed code flip %",
                "BF cosine",
                "NV cosine",
                "BF native erank/d",
                "NV native erank/d",
                "BF native tail energy",
                "NV native tail energy",
            ],
            family_rows,
        )
    policies = []
    for f in sorted((OUT / "stage2_policy").glob("*/comparisons.csv")):
        prec, _, step, activation = f.parent.name.removeprefix("50m_").split("_")
        d = pd.read_csv(f)

        def select(a, ap, b, bp):
            return d[
                (d.old == a) & (d.old_path == ap) & (d.new == b) & (d.new_path == bp)
            ].iloc[0]

        long = select("sft", "full", "t", "full")
        geom = json.loads((f.parent / "geometry.json").read_text())
        policies.append(
            [
                prec.upper(),
                step,
                activation,
                long.kl,
                long.target_dlogp,
                select("t", "cached", "t", "full").kl,
                select("tminus2", "full", "t", "full").kl,
                select("tminus2", "cached", "t", "full").kl,
                select("tminus1", "full", "t", "full").kl,
                geom["adjacent_logit_step_cosine"],
            ]
        )
    table(
        "saved_policy",
        [
            "precision",
            "step",
            "activations",
            "KL SFT→T",
            "Δ target logp",
            "KL cache→full at T",
            "KL age 2, full→full",
            "KL age 2, cache→full",
            "KL last step, full→full",
            "consecutive logit-step cosine",
        ],
        policies,
    )
    cross = []
    for f in sorted((OUT / "stage2_grid").glob("*/contrasts.csv")):
        prec, _, step = f.parent.name.removeprefix("50m_").split("_")
        d = pd.read_csv(f)
        for grid, g in d.groupby("grid"):
            a = g[g.variant == "actual"].iloc[0]
            rev = g[g.variant == "reversed"].iloc[0]
            perm = g[g.variant.str.startswith("shift")]
            cross.append(
                [
                    prec,
                    step,
                    grid,
                    100 * a.changed,
                    a.amplification,
                    a.cosine,
                    a.aligned_multiple,
                    100 * rev.changed,
                    100 * perm.changed.mean(),
                    perm.cosine.mean(),
                ]
            )
    table(
        "saved_grid",
        [
            "learner",
            "step",
            "forward grid",
            "actual changes %",
            "amplification",
            "cosine",
            "aligned multiple",
            "reverse changes %",
            "shifted changes %",
            "shifted cosine",
        ],
        cross,
    )
    report = ROOT / "docs/research/nvfp4_deep_forensics_report.md"
    body = report.read_text()
    for k, t in TABLES.items():
        body = re.sub(
            f"<!-- {k} -->.*?<!-- /{k} -->",
            f"<!-- {k} -->\n\n{t}\n\n<!-- /{k} -->",
            body,
            flags=re.S,
        )
    report.write_text(body)
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 6.5), layout="constrained", sharex=True, sharey=True
    )
    for col, prec in enumerate(("BF16", "NVFP4")):
        folder = latest[prec]
        v = int(folder.name.split("_")[-1])
        with np.load(folder / "spectra.npz") as archive:
            for ax, first in zip(axes[:, col], (v - 1, 0)):
                for suffix, label, color in [
                    ("delta", "Master update", "#206789"),
                    ("effective_delta", "Forward-weight update", "#b24026"),
                ]:
                    s = archive[
                        f"model.layers.5.mlp.down_proj.weight/{first}_to_{v}/{suffix}"
                    ].astype(float)
                    ax.plot(
                        np.arange(1, len(s) + 1),
                        np.maximum(s / s[0], 1e-16),
                        lw=1.5,
                        label=label,
                        color=color,
                    )
                ax.set_title(f"{prec} · {first}→{v}")
                ax.set_yscale("log")
                ax.set_ylim(1e-8, 2)
                ax.grid(axis="y", alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel("Singular value index")
    for ax in axes[:, 0]:
        ax.set_ylabel("Singular value / leading value")
    axes[0, 0].legend(frameon=False)
    fig.savefig(OUT / "real_learner_spectra.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
