"""Render numeric tables for the report and comparative weight aggregates."""

import json
import re
import shutil

import numpy as np
import pandas as pd

from fetch import CACHE, ROOT, PRIMARY

OUT = ROOT / "results/forensics"
tables = {}


def table(key, columns, rows):
    def fmt(x):
        if callable(x):
            raise TypeError(f"Table {key} contains a callable instead of a scalar")
        if isinstance(x, (float, np.floating)) and not np.isfinite(x):
            return "undefined"
        if isinstance(x, (float, np.floating)):
            return f"{x:.4g}"
        return str(x)

    tables[key] = "\n".join(
        "| " + " | ".join(map(fmt, row)) + " |" for row in [columns, ["---"] * len(columns), *rows]
    )


def vals(df, column):
    return np.average(df[column], weights=df.n)


def summary(d):
    n = d.n.sum()
    d2 = d.d2.sum()
    actual = d.actual2.sum()
    return dict(
        flip=vals(d, "flip"),
        actual_change=vals(d, "actual_change"),
        value_change=vals(d, "value_change"),
        scale_flip=vals(d, "scale_flip"),
        delta=np.sqrt(d2),
        d_over_err=np.sqrt(d2 / d.before_err2.sum()),
        d_over_w=np.sqrt(d2 / d.before_w2.sum()),
        amp=np.sqrt(actual / d2),
        cos=(d.actual_dot.sum() / np.sqrt(actual * d2) if actual * d2 else np.nan),
        snr=np.sqrt(d.after_w2.sum() / d.after_err2.sum()),
        pre_snr=np.sqrt(d.before_w2.sum() / d.before_err2.sum()),
        zero=vals(d, "after_zero"),
        top=vals(d, "after_max_code"),
        max_scale=vals(d, "after_scale_max"),
        under=vals(d, "after_scale_zero"),
        scale_p01=d.after_scale_p01.median(),
        scale_p50=d.after_scale_p50.median(),
        scale_p99=d.after_scale_p99.median(),
        kurt=d.after_kurtosis.median(),
        max_sigma=d.after_max_sigma.max(),
        gap=np.sqrt(d.gap2.sum() / n),
        relative_gap=d.relative_gap_median.median(),
        above=vals(d, "above_gap"),
        samecode_energy=(d.samecode_qd2.sum() / d.qd2.sum() if d.qd2.sum() else np.nan),
        sr_w=np.median(d.after_stable / d.dim),
        er_w=np.median(d.after_effective / d.dim),
        sr_d=np.median(d.delta_stable / d.dim),
        er_d=np.median(d.delta_effective / d.dim),
        sr_eff=np.median(d.effective_delta_stable / d.dim),
        er_eff=np.median(d.effective_delta_effective / d.dim),
        tail=d.delta_tail_energy.median(),
        eff_tail=d.effective_delta_tail_energy.median(),
    )


def render():
    h = pd.read_pickle(CACHE / "histories.pkl")
    e = pd.read_csv(OUT / "endpoints.csv").set_index("name")
    o = pd.read_csv(OUT / "online.csv")
    fits = pd.read_csv(ROOT / "results/pavel_repro/run_fits.csv").set_index("name")
    read = lambda name: json.loads((OUT / name).read_text())
    weights = pd.concat(
        [pd.read_csv(f) for f in (OUT / "weights").glob("*.csv")], ignore_index=True
    )
    aggs = [
        dict(name=name, transition=tr, **summary(d))
        for (name, tr), d in weights.groupby(["name", "transition"])
    ]
    ag = pd.DataFrame(aggs)
    ag.to_csv(OUT / "weight_summary.csv", index=False)
    a = ag.set_index(["name", "transition"])
    principal = [b + "_" + p for b in PRIMARY for p in ("bf16", "nvfp4")]
    allrows = []
    for n, r in e[e.stage == 1].iterrows():
        fit = fits.loc[n]
        z = h[h.name == n]
        allrows.append(
            [
                n,
                fit.L_pt,
                r.steps,
                *[
                    100 * r[k]
                    for k in ["initial_B34", "B34_p1", "B34_p8", "overall_p1", "overall_p8"]
                ],
                z["critic/score/mean"].mean(),
                z["rollout_corr/kl_k3"].mean(),
            ]
        )
    table(
        "all",
        [
            "SFT parent",
            "PT loss",
            "steps",
            "initial B34 %",
            "final B34 @1 %",
            "B34 @8 %",
            "all @1 %",
            "all @8 %",
            "train reward",
            "behavior k3",
        ],
        allrows,
    )
    rows = []
    for n in principal:
        z = h[h.name == n]
        s = z.iloc[0]
        rows.append(
            [
                n,
                s["rollout_corr/kl_k3"],
                z["rollout_corr/kl_k3"].mean(),
                z["rollout_corr/ess_fraction"].mean(),
                100 * z["actor/pg_clipfrac"].mean(),
                z["actor/kl_loss"].mean(),
                z["actor/grad_norm"].mean(),
                1e5 * z["actor/weight_drift_rel_l2"].mean(),
                100 * z["actor/logit_drift_rel_l2"].mean(),
            ]
        )
    table(
        "diag",
        [
            "run",
            "k3 step 1",
            "k3 mean",
            "ESS/N",
            "active PPO clip %",
            "reference k3 loss",
            "grad norm",
            "relative ΔW ×10⁵",
            "relative Δlogits %",
        ],
        rows,
    )
    rows = []
    for n in principal:
        z = h[h.name == n]
        pair = lambda k: " → ".join(f"{g[k].mean():.3f}" for g in [z.iloc[:100], z.iloc[-100:]])
        rows.append(
            [
                n,
                pair("critic/score/mean"),
                pair("rollout_corr/rollout_neg_log_prob_mean"),
                pair("response_length/mean"),
                pair("zero_group"),
                f"{z.var_lo.mean():.4f}–{z.var_hi.mean():.4f}",
                pair("response_length/clip_ratio"),
            ]
        )
    table(
        "trajectories",
        [
            "run",
            "train reward",
            "sampled policy NLL",
            "response tokens",
            "zero-adv groups",
            "group variance bounds¹",
            "length cap fraction",
        ],
        rows,
    )
    rows = []
    for n in principal:
        z = o[o.name == n]

        def event(m):
            prefix = "core" if m == "reward" else "aux"
            x = (
                sum(
                    (z[f"val-{prefix}/test_{b}/{m}/mean@1"] * ct).round()
                    for b, ct in [("B3", 267), ("B4", 287)]
                )
                / 554
            )
            return f"{100 * x.iloc[0]:.2f} → {100 * x.iloc[-3:].mean():.2f}"

        rows.append(
            [n, event("first_move_legality_score"), event("first_move_score"), event("reward")]
        )
    table(
        "first",
        ["run", "legal parsed first move %", "correct first move %", "whole line correct %"],
        rows,
    )
    b = e.loc[principal[-2]]
    n = e.loc[principal[-1]]
    rows = []
    for t, N in zip(
        ["B1", "B2", "B3", "B4", "B5", "B34", "overall"], [310, 299, 267, 288, 320, 555, 1484]
    ):
        c, d = b[t + "_p8"], n[t + "_p8"]
        i, j = b[t + "_p1"] / c, n[t + "_p1"] / d
        rows.append(
            [
                t,
                N,
                f"{100 * b[t + '_p1']:.2f} / {100 * n[t + '_p1']:.2f}",
                f"{round(c * N)} / {round(d * N)}",
                f"{100 * i:.2f} / {100 * j:.2f}",
                100 * (c - d) * (i + j) / 2,
                100 * (i - j) * (c + d) / 2,
            ]
        )
    table(
        "tier",
        [
            "tier",
            "puzzles",
            "pass@1 % BF / NV",
            "hit at least once BF / NV",
            "success % among hit puzzles BF / NV",
            "coverage contribution pp",
            "repeat-success contribution pp",
        ],
        rows,
    )
    rows = []
    for n in e[e.stage == 2].index:
        z = h[h.name == n]
        r = e.loc[n]
        rows.append(
            [
                n,
                100 * r.initial_B34,
                100 * r.B34_p1,
                100 * r.overall_p1,
                100 * r.overall_p8,
                z["rollout_corr/kl_k3"].mean(),
                z["rollout_corr/ess_fraction"].mean(),
                100 * z.zero_group.mean(),
                z["response_length/mean"].iloc[-100:].mean(),
            ]
        )
    table(
        "stage2",
        [
            "completed run",
            "initial B34 %",
            "final B34 %",
            "overall @1 %",
            "overall @8 %",
            "k3",
            "ESS/N",
            "zero groups %",
            "late length",
        ],
        rows,
    )
    rows = []
    for n in principal:
        r = a.loc[n, "pt_sft"]
        rows.append(
            [
                n,
                r.pre_snr,
                r.snr,
                r.d_over_w,
                r.d_over_err,
                r.gap,
                100 * r.flip,
                100 * r.value_change,
                100 * r.scale_flip,
                r.er_d,
                r.sr_d,
            ]
        )
    table(
        "sft",
        [
            "parent → SFT",
            "PT SNR",
            "SFT SNR",
            "Δ/W",
            "Δ/PT noise",
            "PT RMS gap",
            "code flip %",
            "NV value change %",
            "E4 scale flip %",
            "erank(Δ)/d",
            "stable(Δ)/d",
        ],
        rows,
    )
    rows = []
    for n in principal:
        r = a.loc[n, "pt_sft"]
        rows.append(
            [
                n,
                f"{r.scale_p01:g} / {r.scale_p50:g} / {r.scale_p99:g}",
                100 * r.max_scale,
                100 * r.under,
                100 * r.top,
                100 * r.zero,
                r["kurt"],
                r.max_sigma,
                r.er_w,
                r.sr_w,
            ]
        )
    table(
        "blocks",
        [
            "SFT",
            "E4 scale p1/50/99¹",
            "scale=448 %",
            "scale=0 %",
            "code ±6 %",
            "zero code %",
            "kurtosis¹",
            "max abs(W)/σ",
            "erank(W)/d",
            "stable(W)/d",
        ],
        rows,
    )
    bounds = pd.read_csv(OUT / "drift_bounds.csv").set_index("name")
    rows = []
    for n in principal:
        r = bounds.loc[n]
        rows.append(
            [
                n,
                r.initial_norm,
                r.projection_norm,
                r.noise_norm,
                100 * r.relative_endpoint_upper,
                r.delta_over_noise_upper,
                f"{r.absolute_step_lower:.6f}–{r.absolute_step_upper:.6f}",
            ]
        )
    table(
        "bounds",
        [
            "historical run",
            "SFT all-param norm",
            "projection norm",
            "NV error norm",
            "max Δ/all W₀ %",
            "max projection Δ/error",
            "mean abs step bounds",
        ],
        rows,
    )
    rows = []
    for n in principal:
        f = OUT / f"replay_{n}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f).set_index(["weight", "activation"])
        vals_ = [
            d.loc[z, "kv_to_full"]
            for z in [("bf16", "bf16"), ("nvfp4", "bf16"), ("bf16", "nvfp4"), ("nvfp4", "nvfp4")]
        ]
        rows.append(
            [n, *vals_, 100 * d.loc[("nvfp4", "nvfp4"), "argmax_change"], d.same_shape_max.max()]
        )
    table(
        "replay",
        [
            "frozen SFT",
            "BF W + BF A",
            "NV W + BF A",
            "BF W + NV A",
            "NV W + NV A",
            "NV/NV top-1 changes %",
            "same-shape max Δlogp",
        ],
        rows,
    )
    for trans, key in [("probe", "probe"), ("chess_pilot", "pilot")]:
        rows = []
        for n in principal:
            if (n, trans) not in a.index:
                continue
            r = a.loc[n, trans]
            j = read((f"chess_pilot_{n}" if trans == "chess_pilot" else f"update_{n}") + ".json")
            rows.append(
                [
                    n,
                    "/".join(str(int(x)) for x in j["wins"]),
                    r.delta,
                    r.d_over_err,
                    100 * r.flip,
                    100 * r.actual_change,
                    r.amp,
                    r.cos,
                    r.er_d,
                    r.er_eff,
                ]
            )
        table(
            key,
            [
                "fresh update",
                "wins per group /8",
                "master Δ norm",
                "Δ/NV error",
                "NV code flip %",
                "native value change %",
                "native Δ / master Δ",
                "cos(native, master)",
                "erank master/d",
                "erank native/d",
            ],
            rows,
        )
    rows = []
    for n in principal:
        if (n, "chess_pilot") not in a.index:
            continue
        r = a.loc[n, "chess_pilot"]
        d = weights[(weights.name == n) & (weights.transition == "chess_pilot")]
        rms = np.sqrt(d.d2.sum() / d.n.sum())
        rows.append(
            [
                n,
                r.gap,
                rms,
                rms / r.gap,
                100 * r.above,
                100 * r.scale_flip,
                100 * r.samecode_energy,
                f"{r.pre_snr:.6f} → {r.snr:.6f}",
            ]
        )
    table(
        "gaps",
        [
            "pilot",
            "RMS SFT gap",
            "RMS master step",
            "RMS step/gap",
            "abs step ≥ gap %",
            "E4 scale flip %",
            "NV Δ energy on unchanged codes %",
            "NV SNR before → after",
        ],
        rows,
    )
    rows = []
    for n in principal[-2:]:
        g = weights[(weights.name == n) & (weights.transition == "chess_pilot")]
        for proj, d in g.groupby("projection"):
            r = pd.Series(summary(d))
            rows.append(
                [
                    n.split("_")[-1],
                    proj,
                    1e4 * r.d_over_w,
                    100 * r.flip,
                    r.amp,
                    r.cos,
                    r.sr_d,
                    r.sr_eff,
                    r["tail"],
                    r.eff_tail,
                ]
            )
    table(
        "layers",
        [
            "50M pilot",
            "projection",
            "master Δ/W ×10⁴",
            "NV flip %",
            "amplification",
            "cosine",
            "stable Δ/d",
            "stable native Δ/d",
            "master tail energy",
            "native tail energy",
        ],
        rows,
    )
    rows = []
    for n in principal[1::2]:
        f = OUT / f"scale_{n}_probe.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f)
        sel = lambda m, mode: r[(r.multiplier == m) & (r["mode"] == mode)].iloc[0]
        live = sel(1, "live")
        fix = sel(1, "fixed_scale")
        rows.append(
            [
                n,
                100 * live.flips,
                100 * fix.flips,
                100 * live.e4_changed_block_energy,
                100 * live.code_changed_energy,
                live.amplification,
                fix.amplification,
                sel(0.1, "live")["cos"],
                live["cos"],
                sel(10, "live")["cos"],
            ]
        )
    table(
        "scales",
        [
            "NV parent",
            "live flip %",
            "fixed-scale flip %",
            "energy on E4-changing blocks %",
            "energy on changed codes %",
            "live amp",
            "fixed amp",
            "cos 0.1×",
            "cos 1×",
            "cos 10×",
        ],
        rows,
    )
    rows = []
    for name in principal:
        path = OUT / f"update_logits_{name}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path).set_index("subset")
        rows.append(
            [
                name,
                *[frame.loc[k, "base_to_new_kl"] for k in ("projections", "other", "all")],
                frame.loc["projections", "cosine_with_full"],
                frame.loc["other", "cosine_with_full"],
                frame.loc["all", "interaction_over_full"],
                f"{int(frame.loc['all', 'top1_changes'])}/{int(frame.loc['all', 'predictor_positions'])}",
            ]
        )
    table(
        "subsets",
        [
            "chess pilot",
            "KL projections only",
            "KL other only",
            "KL full",
            "cos(projections, full)",
            "cos(other, full)",
            "interaction / full norm",
            "new top choices / positions",
        ],
        rows,
    )
    report = ROOT / "docs/research/nvfp4_deep_forensics_report.md"
    if report.exists():
        body = report.read_text()
        for key, t in tables.items():
            body = re.sub(
                f"<!-- {key} -->.*?<!-- /{key} -->",
                f"<!-- {key} -->\n\n{t}\n\n<!-- /{key} -->",
                body,
                flags=re.S,
            )
        report.write_text(body)
    for f in CACHE.glob("*m_*/spectra_*.npz"):
        dest = OUT / "spectra" / f.parent.name / f.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)


if __name__ == "__main__":
    render()
