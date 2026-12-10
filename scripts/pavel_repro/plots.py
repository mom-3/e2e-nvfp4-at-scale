"""Offline, paired figure panels for the chess sweeps. All model fits use reward fractions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
import numpy as np
from scipy.stats import linregress, t as student_t

from analysis import (
    OUT,
    PREC,
    SIZES,
    arr,
    score,
    csv_rows,
    fit_run,
    chin_loss,
    chin_tokens,
    expfit,
    exp_predict,
    design,
    pre_sft_cost,
)
from extract import ROOT, TIERS
from frontier import empirical

FIG = ROOT / "figures"
DEST = FIG / "pavel_repro"
COL = {"bf16": "#176584", "nvfp4": "#bd522f"}
NAME = {"bf16": "BF16", "nvfp4": "E2E NVFP4"}
SC = {"5m": "#718397", "10m": "#2a7891", "20m": "#9067a0", "50m": "#b97925"}
MARK = {"5m": "D", "10m": "o", "20m": "s", "50m": "^"}
INK = "#233341"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "semibold",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#adb8bf",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#dde3e6",
        "grid.linewidth": 0.55,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.7,
        "svg.fonttype": "none",
        "svg.hashsalt": "pre2post-chess",
        "savefig.facecolor": "white",
    }
)


def save(fig, name, title, note, alias=None):
    fig.suptitle(title, x=0.065, y=0.984, ha="left", fontsize=15, fontweight="semibold")
    from matplotlib.font_manager import FontProperties

    renderer = fig.canvas.get_renderer()
    font = FontProperties(size=8)
    lines = []
    for paragraph in note.splitlines():
        words = []
        for word in paragraph.split():
            proposed = " ".join(words + [word])
            if (
                words
                and renderer.get_text_width_height_descent(proposed, font, False)[0] > 0.89 * fig.bbox.width
            ):
                lines.append(" ".join(words))
                words = []
            words.append(word)
        lines.append(" ".join(words))
    fig.text(0.065, 0.017, "\n".join(lines), ha="left", va="bottom", fontproperties=font, color="#415462")
    h = fig.get_figheight()
    fig.tight_layout(rect=(0.014, 0.02 + (0.15 * len(lines) + 0.07) / h, 0.985, 1 - 0.37 / h), pad=1.15)
    svg = DEST / (name + ".svg")
    fig.savefig(svg, dpi=180, metadata={"Date": None})
    # Matplotlib emits trailing spaces on path coordinates. Keep the reviewable SVGs clean.
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(DEST / (name + ".png"), dpi=180)
    if alias:
        (FIG / alias).write_bytes((DEST / (name + ".svg")).read_bytes())
    plt.close(fig)


def sub(rows, p):
    return [r for r in rows if r["precision"] == p]


def pts(ax, rows, x, y, scale=100):
    for r, v, w in zip(rows, x, y):
        ax.scatter(
            v,
            w * scale,
            marker=MARK[r["size"]],
            s=35,
            facecolor=COL[r["precision"]],
            edgecolor="white",
            linewidth=0.55,
            zorder=4,
        )


def leg_sizes(ax, sizes=("10m", "20m", "50m")):
    ax.legend(
        handles=[Line2D([], [], color=INK, marker=MARK[s], lw=0, label=s.upper()) for s in sizes],
        ncol=len(sizes),
        handlelength=0.8,
        columnspacing=0.7,
        loc="best",
    )


def trend(ax, x, y, color, ci=False):
    x, y = np.asarray(x), np.asarray(y)
    g = np.linspace(x.min(), x.max(), 121)
    f = linregress(x, y)
    pred = f.intercept + f.slope * g
    ax.plot(g, pred, color=color)
    if ci:
        se = np.sqrt(np.sum((y - f.intercept - f.slope * x) ** 2) / (len(x) - 2))
        d = (
            student_t.ppf(0.975, len(x) - 2)
            * se
            * np.sqrt(1 / len(x) + (g - x.mean()) ** 2 / sum((x - x.mean()) ** 2))
        )
        ax.fill_between(g, pred - d, pred + d, color=color, alpha=0.10, lw=0)
    return f


def pretrain(pt, fits):
    fig, ax = plt.subplots(2, 3, figsize=(12.7, 7), sharey="col")
    for i, p in enumerate(PREC):
        rows = sub(pt, p)
        pars = fits[p]["chin"]
        for sz in SIZES:
            v = sorted([r for r in rows if r["size"] == sz], key=lambda r: r["T"])
            t = arr(v, "T")
            line = np.geomspace(t.min(), t.max())
            ax[i, 0].plot(line / 1e9, chin_loss(pars, v[0]["N"], line), color=SC[sz], lw=1.45)
            ax[i, 0].scatter(t / 1e9, arr(v, "L_pt"), c=SC[sz], marker=MARK[sz], s=21, label=sz.upper())
        ax[i, 0].set(
            xscale="log", xlabel="Pretraining tokens (billions)", ylabel=NAME[p] + "\nValidation NLL (nats)"
        )
        ax[i, 0].legend(ncol=2)
        # Curves within measured size and overall observed token limits, with raw points at actual budgets.
        n = np.geomspace(min(arr(rows, "N")), max(arr(rows, "N")), 200)
        budgets = np.array([1e17, 2e17, 4e17, 8e17, 16e17])
        norm = LogNorm(6e16, 1.3e19)
        cmap = plt.get_cmap("viridis")
        for c in budgets:
            t = c / (6 * n)
            ok = (t >= min(arr(rows, "T"))) & (t <= max(arr(rows, "T")))
            ax[i, 1].plot(n[ok] / 1e6, chin_loss(pars, n[ok], t[ok]), color=cmap(norm(c)))
            opt = c / (6 * chin_tokens(pars, c))
            if n[ok].min() <= opt <= n[ok].max():
                ax[i, 1].plot(
                    opt / 1e6,
                    chin_loss(pars, opt, c / (6 * opt)),
                    "*",
                    color=cmap(norm(c)),
                    mec=INK,
                    mew=0.6,
                    ms=10,
                )
        cm = ax[i, 1].scatter(
            arr(rows, "N") / 1e6,
            arr(rows, "L_pt"),
            c=6.0 * arr(rows, "N") * arr(rows, "T"),
            cmap=cmap,
            norm=norm,
            s=17,
            zorder=3,
        )
        # Reference allocation T/N=20, drawn only in the displayed model-size domain.
        n20 = n[(20 * n >= min(arr(rows, "T"))) & (20 * n <= max(arr(rows, "T")))]
        if n20.size:
            ax[i, 1].plot(n20 / 1e6, chin_loss(pars, n20, 20 * n20), ":", color=INK, label="T / N = 20")
            ax[i, 1].legend()
        fig.colorbar(cm, ax=ax[i, 1], label="Pretraining FLOPs", fraction=0.04, pad=0.02)
        ax[i, 1].set(xscale="log", xlabel="Parameters (millions)", ylabel="Validation NLL (nats)")
        for speed, ls in [(1, "-")] + ([(2, "--")] if i == 1 else []):
            cost = np.geomspace(1e17, 3e18, 150)
            c = cost * speed
            nt = c / (6 * chin_tokens(pars, c))
            # Conditional optimum over the measured marginal N and T domains.
            lower = np.maximum(n.min(), c / (6 * max(arr(rows, "T"))))
            upper = np.minimum(n.max(), c / (6 * min(arr(rows, "T"))))
            nstar = np.clip(nt, lower, upper)
            ok = lower <= upper
            ax[i, 2].plot(
                cost[ok],
                chin_loss(pars, nstar[ok], c[ok] / (6 * nstar[ok])),
                ls,
                color=COL[p],
                label="Equal FLOPs" if speed == 1 else "Assumed 2× throughput",
            )
        ax[i, 2].set(xscale="log", xlabel="Budget (BF16-equivalent FLOPs)", ylabel="Minimum fitted NLL")
        ax[i, 2].legend()
    for a, t in zip(
        ax[0], ["Checkpoint losses and fits", "Constant-compute sections", "Pretraining frontier"]
    ):
        a.set_title(t)
    save(
        fig,
        "fig08_pretraining",
        "Pretraining loss across model size and token budget",
        "27 BF16 and 17 NVFP4 checkpoints. Stars mark interior model optima. Lines use separate five-parameter Huber fits.\n"
        "The two loss evaluations used different shards. The 2× throughput curve is a scenario in normalized units.",
        "fig1_chinchilla.svg",
    )


def scaling(runs, info):
    fits, ref = info["fits"], info["log10_C_ref"]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.8), sharey="col", sharex="col")
    lo, hi = info["overlap"]
    for i, p in enumerate(PREC):
        rows = sub(runs, p)
        L, B, T, N = (arr(rows, k) for k in ("L_pt", "B", "T", "N"))
        grid = np.linspace(min(L), max(L), 150)
        for at, ls in zip([lo, ref, hi], [":", "-", "--"]):
            vals = arr(rows, "R_ref") + B * (at - ref)
            f = expfit(L, vals)
            ax[i, 0].plot(grid, 100 * exp_predict(f, grid), ls, color=COL[p], label=f"{at:.2f}")
            if at == ref:
                pts(ax[i, 0], rows, L, vals)
        ax[i, 0].legend(
            title="log₁₀ reference FLOPs",
            ncol=3,
            handlelength=1,
            columnspacing=0.6,
            fontsize=7,
            title_fontsize=8,
        )
        ax[i, 0].set(xlabel="Pretraining validation NLL", ylabel=NAME[p] + "\nB3–B4 pass@1 (%)")
        x = np.log10(T)
        pts(ax[i, 1], rows, x, B)
        ax[i, 1].errorbar(
            x, 100 * B, yerr=100 * arr(rows, "B_half95"), fmt="none", ecolor=COL[p], alpha=0.45, lw=0.8
        )
        slope = trend(ax[i, 1], x, 100 * B, COL[p], True)
        ax[i, 1].axhline(0, color=INK, ls=":", lw=0.8)
        ax[i, 1].text(
            0.05, 0.95, f"Token coefficient {slope.slope:+.2f}", transform=ax[i, 1].transAxes, va="top"
        )
        ax[i, 1].set(xlabel="Pretraining tokens (log₁₀ T)", ylabel="Pass@1 gain (pp / RL decade)")
        pred = design(N, T) @ fits[p]["g_params"]
        pts(ax[i, 2], rows, pred * 100, B)
        lim = [min(B.min(), pred.min()) * 100 - 0.2, max(B.max(), pred.max()) * 100 + 0.2]
        ax[i, 2].plot(lim, lim, ls="--", color="#77858c", lw=1)
        ax[i, 2].set(xlabel="Predicted gain (pp / RL decade)", ylabel="Observed gain (pp / RL decade)")
        ax[i, 2].text(0.04, 0.95, f"$R^2$ = {fits[p]['g_r2']:.2f}", va="top", transform=ax[i, 2].transAxes)
    for a, t in zip(
        ax[0],
        [
            "(a) Reward at reference compute",
            "(b) Slope versus pretraining tokens",
            "(c) Joint size and token fit",
        ],
    ):
        a.set_title(t)
    leg_sizes(ax[1, 2])
    save(
        fig,
        "fig03_local_rl",
        "What predicts the local rate of RL improvement?",
        "Points are individual runs. In (a) points use the middle anchor. In (b) bars and bands show conditional 95% OLS intervals.\n"
        "Each slope uses one rollout on each of 554 puzzles every 50 updates. Intervals describe fit uncertainty within this single-seed sweep.",
    )


def empirical_fig(runs):
    fig, ax = plt.subplots(3, 2, figsize=(10, 8.4), sharey="row")
    for j, p in enumerate(PREC):
        for i, sz in enumerate(("10m", "20m", "50m")):
            a = ax[i, j]
            rows = sorted([r for r in sub(runs, p) if r["size"] == sz], key=lambda r: r["T"])
            for r, c in zip(rows, ["#a2acbd", "#527e99", "#25445b"]):
                c0 = pre_sft_cost(r)
                x = np.r_[c0, c0 + arr(r["traj"], "C_rl")]
                y = 100 * np.r_[r["R0"], arr(r["traj"], "b3b4")]
                a.plot(x, y, ".-", ms=3, lw=0.95, color=c, label=f"{r['T'] / 1e9:.2f}B")
                a.plot(x[0], y[0], "o", mfc="white", mec=c, ms=5)
            fr = empirical(rows)
            a.step([v[0] for v in fr], [100 * v[1] for v in fr], where="post", color=COL[p], lw=1.6)
            for r in rows[1:-1]:
                q = next((v for v in fr if v[2] == r["name"]), None)
                if q:
                    a.annotate(
                        f"{100 * q[3]:.1f}% RL",
                        (q[0], q[1] * 100),
                        xytext=(3, 7),
                        textcoords="offset points",
                        fontsize=7,
                    )
            a.set(xscale="log", ylabel=sz.upper() + "   Pass@1 (%)", xlabel="Total compute (FLOPs)")
            a.legend(ncol=3, title="Pretraining tokens", fontsize=7, title_fontsize=7, loc="best")
        ax[0, j].set_title(NAME[p])
    save(
        fig,
        "fig02_empirical",
        "Measured RL trajectories and their budget frontier",
        "Filtered B3–B4. Rings mark SFT. The colored staircase connects non-dominated checkpoints under an at-most budget.\n"
        "Total cost includes pretraining, SFT input tokens and RL. The original aggregate pass@16 trajectories were unavailable.",
    )


def endpoints(runs):
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.3), sharey=True, sharex=True)
    for i, k in enumerate([1, 8]):
        for j, sz in enumerate(("10m", "20m", "50m")):
            a = ax[i, j]
            for p in PREC:
                rows = sorted([r for r in sub(runs, p) if r["size"] == sz], key=lambda r: r["T"])
                for r, style in zip(rows, [":", "--", "-"]):
                    y = [r["full_eval"][f"val-chess/{tier}/pass@{k}"] * 100 for tier in TIERS]
                    a.plot(
                        TIERS,
                        y,
                        style,
                        marker=MARK[sz],
                        ms=3,
                        color=COL[p],
                        lw=1.3,
                        label=f"{NAME[p]} {r['T'] / 1e9:.2f}B",
                    )
            if i == 0:
                a.set_title(sz.upper() + f"  ·  step {rows[0]['end']}")
            if j == 0:
                a.set_ylabel(f"Final pass@{k} (%)")
            if i == 1:
                a.set_xlabel("Difficulty tier")
            if i == 0:
                a.legend(fontsize=6, ncol=2, columnspacing=0.5)
    save(
        fig,
        "difficulty_endpoints",
        "How often does the final policy solve each tier?",
        "All 18 terminal checkpoints, 1,484 puzzles, eight rollouts per puzzle. Pass@1 is the sample mean. Pass@8 counts any success.\n"
        "These outcomes cannot identify move-level tail discovery or sharpening (paper Fig. 5).",
    )
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.9))
    for a, k in zip(ax, [1, 8]):
        for p in PREC:
            rows = sub(runs, p)
            x = np.array([pre_sft_cost(r) + r["traj"][-1]["C_rl"] for r in rows])
            y = arr(rows, f"final_b1b4_p{k}")
            pts(a, rows, x, y)
            fr = empirical(rows, f"final_b1b4_p{k}")
            a.step([q[0] for q in fr], [q[1] * 100 for q in fr], where="post", color=COL[p], label=NAME[p])
        a.set(xscale="log", xlabel="Total compute (FLOPs)", ylabel=f"B1–B4 pass@{k} (%)")
        a.set_title(f"Final pass@{k}")
        a.legend()
    save(
        fig,
        "fig02_terminal_b1b4",
        "Terminal benchmark scores at measured compute",
        "B1–B4 (1,164 puzzles), puzzle-weighted. Steps connect non-dominated final checkpoints across sizes.\n"
        "Circles 10M, squares 20M, triangles 50M. Pass@8 uses the available eight samples per puzzle.",
    )


def sft_and_forms(runs):
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 6.6), sharey="col")
    forms = ["Linear", "Quadratic", "Power", "Exponential", "Inverse", "Offset exp."]
    colors = ["#5c7084", "#93678a", "#a27728", "#568854", "#87939d", "#203f56"]
    records = []
    for i, p in enumerate(PREC):
        rows = sub(runs, p)
        L = arr(rows, "L_pt")
        grid = np.linspace(min(L), max(L), 180)
        for j, k in enumerate(["R_ref", "R0"]):
            y = arr(rows, k)
            a = ax[i, j]
            pts(a, rows, L, y)
            for label, col in zip(forms, colors):
                if label in ["Linear", "Quadratic"]:
                    b = np.polyfit(L, y, 1 if label == "Linear" else 2)
                    fn = lambda x: np.polyval(b, x)
                elif label == "Inverse":
                    b = np.polyfit(1 / L, y, 1)
                    fn = lambda x: np.polyval(b, 1 / x)
                else:
                    power = label == "Power"
                    b = expfit(L, y, offset=label == "Offset exp.", power=power)
                    fn = lambda x: exp_predict(b, x, power)
                pred = fn(L)
                m = score(y, pred)
                # K includes the Gaussian residual variance in AICc.
                n = len(L)
                K = 4 if label in ["Quadratic", "Offset exp."] else 3
                aicc = n * np.log(np.mean((y - pred) ** 2)) + 2 * K + 2 * K * (K + 1) / (n - K - 1)
                a.plot(
                    grid,
                    100 * fn(grid),
                    color=col,
                    ls="-" if label == "Offset exp." else "--",
                    lw=1.6 if label == "Offset exp." else 1,
                    label=label,
                )
                records.append(dict(precision=p, target=k, model=label, aicc=aicc, **m))
            a.set(xlabel="Pretraining validation NLL", ylabel=NAME[p] + "   Pass@1 (%)")
    ax[0, 0].set_title("RL reward at the common reference compute")
    ax[0, 1].set_title("Initial reward after SFT")
    ax[1, 1].legend(ncol=2, fontsize=7)
    save(
        fig,
        "fig10_reward_forms",
        "Alternative fits to reference and initial reward",
        "Nine runs per fit, filtered B3–B4. Predictions stop at each precision’s observed loss range. Model statistics are in model_comparison.csv.",
    )
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for a, p in zip(ax, PREC):
        rows = sub(runs, p)
        L, Y = arr(rows, "L_pt"), arr(rows, "R0")
        pts(a, rows, L, Y)
        grid = np.linspace(min(L), max(L))
        for model, ls in [("Linear", "--"), ("Exponential", "-")]:
            line = (
                np.poly1d(np.polyfit(L, Y, 1))
                if ls == "--"
                else lambda x: exp_predict(expfit(L, Y, False), x)
            )
            a.plot(
                grid,
                100 * line(grid),
                ls,
                color=COL[p],
                label=f"{model}   $R^2$ {score(Y, line(L))['r2']:.2f}",
            )
        a.legend()
        a.set(title=NAME[p], xlabel="Pretraining validation NLL", ylabel="Post-SFT B3–B4 pass@1 (%)")
    save(
        fig,
        "fig17_sft_floor",
        "Post-SFT reward before the first RL update",
        "One rollout per puzzle at step zero. The exponential fit supplies the SFT floor in the allocation model.",
    )
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for a, p in zip(ax, PREC):
        for sz in ("10m", "20m", "50m"):
            rs = sorted([r for r in sub(runs, p) if r["size"] == sz], key=lambda r: r["T"])
            a.plot(
                6.0 * arr(rs, "N") * arr(rs, "T"),
                100 * arr(rs, "R0"),
                marker=MARK[sz],
                color=SC[sz],
                label=sz.upper(),
            )
        a.set(title=NAME[p], xscale="log", xlabel="Pretraining FLOPs", ylabel="Post-SFT B3–B4 pass@1 (%)")
        a.legend()
    save(
        fig,
        "fig09_sft_compute",
        "Reasoning-trace SFT across pretraining budgets",
        "Partial Fig. 9. One thinking-SFT recipe and the B3–B4 step-zero evaluation are available for both precisions.",
    )
    return records


def slope_forms(runs, info, key="b3b4"):
    fig, ax = plt.subplots(2, 4, figsize=(13.2, 6.0), sharey=True)
    records = []
    for i, p in enumerate(PREC):
        rows = sub(runs, p)
        N, T, L = (arr(rows, k) for k in ("N", "T", "L_pt"))
        B = np.array([fit_run(r, info["log10_C_ref"], key=key)[1] for r in rows])
        X = design(N, T)
        g = np.linalg.lstsq(X, B, rcond=None)[0]
        for j, x in enumerate([np.log10(T), np.log10(T / N), 100 * (X @ g), L]):
            a = ax[i, j]
            pts(a, rows, x, B)
            if j == 2:
                pred = X @ g
                lo, hi = 100 * min(pred.min(), B.min()), 100 * max(pred.max(), B.max())
                a.plot([lo, hi], [lo, hi], "--", color=INK, lw=1)
            else:
                fit = trend(a, x, 100 * B, COL[p])
                pred = (fit.intercept + x * fit.slope) / 100
            m = score(B, pred)
            records.append(
                dict(precision=p, target=key, model=["tokens", "ratio", "joint", "loss"][j], **m)
            )
            a.text(0.04, 0.94, f"$R^2$ {m['r2']:.2f}", transform=a.transAxes, va="top", fontsize=8)
            a.axhline(0, lw=0.7, color="#839099", ls=":")
            a.set_xlabel(["log₁₀ T", "log₁₀ (T / N)", "Predicted gain (pp / decade)", "Validation NLL"][j])
            if j == 0:
                a.set_ylabel(NAME[p] + "\nGain (pp / RL decade)")
    for a, title in zip(ax[0], ["Tokens", "Tokens per parameter", "Joint prediction", "Pretraining loss"]):
        a.set_title(title)
    leg_sizes(ax[1, 3])
    tag = "fig11_slope_forms" if key == "b3b4" else "slope_forms_" + key
    pop = "B3–B4" if key == "b3b4" else key
    save(
        fig,
        tag,
        f"Predicting RL improvement on {pop}",
        "Each point is one scheduled-validation trajectory. The joint panel compares predictions with observations on the identity line.",
    )
    return records


def loo_fig(runs, mode):
    fig, ax = plt.subplots(3, 6, figsize=(15.2, 7.8), sharey="row")
    for i, sz in enumerate(("10m", "20m", "50m")):
        for j, p in enumerate(PREC):
            rows = sorted([r for r in sub(runs, p) if r["size"] == sz], key=lambda r: r["T"])
            for k, r in enumerate(rows):
                a = ax[i, 3 * j + k]
                x = arr(r["traj"], "log10_C")
                a.plot(x, arr(r["traj"], "b3b4") * 100, ".", ms=3, color="#526570")
                a.plot(x, (r["R_ref"] + r["B"] * (x - r["ref"])) * 100, ":", color="#526570", lw=1.3)
                res = r["loo_" + mode]
                pred = np.array(res["values"])
                valid = np.all((0 <= pred) & (pred <= 1))
                if valid:
                    a.plot(x, pred * 100, color=COL[p])
                else:
                    a.text(
                        0.04,
                        0.84,
                        "Prediction above 100%",
                        transform=a.transAxes,
                        va="top",
                        fontsize=7,
                        color=COL[p],
                    )
                a.set_title(f"{NAME[p]}   {r['T'] / 1e9:.2f}B", fontsize=8)
                a.text(
                    0.04,
                    0.96,
                    (f"RMSE {100 * res['rmse']:.1f} pp" if valid else "Extrapolation failed"),
                    transform=a.transAxes,
                    va="top",
                    fontsize=7,
                )
                if k == 0 and j == 0:
                    a.set_ylabel(sz.upper() + "   Pass@1 (%)")
                if i == 2:
                    a.set_xlabel("log₁₀ RL FLOPs")
    predicted = mode == "chinchilla"
    save(
        fig,
        "fig14_loo_chinchilla" if predicted else "fig15_loo_observed",
        "Held-out RL trajectories using "
        + ("predicted pretraining loss" if predicted else "measured pretraining loss"),
        "Each colored line predicts one held-out run from the eight other runs of its precision. Gray dots are observations, dotted lines their local fits.\n"
        "The pretraining surface stays fixed across folds. The out-of-range 50M NVFP4 prediction is flagged. Raw values are retained in the summary.",
    )


def ceilings(runs):
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.3), sharey=True)
    for i, p in enumerate(PREC):
        rows = [r for r in sub(runs, p) if r["size"] == "20m"]
        for j, x in enumerate(
            [arr(rows, "L_pt"), np.log10(arr(rows, "T") / arr(rows, "N")), np.log10(arr(rows, "T"))]
        ):
            a = ax[i, j]
            for t, r in zip(x, rows):
                s = r["sigmoid"]
                q = s["profile90"]
                b = s["boot90"]
                a.vlines(t, 100 * q[0], 100 * q[1], color="#93a5ad", lw=2)
                a.vlines(t, 100 * b[0], 100 * b[1], color=COL[p], lw=4, alpha=0.7)
                a.scatter(t, 100 * s["A"], s=24, color=COL[p], zorder=4)
            a.set_xlabel(["Pretraining validation NLL", "log₁₀ (T / N)", "log₁₀ T"][j])
            if j == 0:
                a.set_ylabel(NAME[p] + "\nFitted ceiling (%)")
    save(
        fig,
        "fig18_ceiling_diagnostic",
        "How well do 20M trajectories constrain a ceiling?",
        "B3–B4 adaptation of Fig. 18. Dots are bounded sigmoid fits, colored bars 90% parametric-bootstrap intervals (500 refits), gray bars 90% WLS profiles.\n"
        "Intervals condition on the sampled SFT floor and binomial noise. The paper used saturated B1–B4 trajectories.",
    )


def project_rl(runs, info):
    fig, ax = plt.subplots(2, 2, figsize=(10.8, 7.4))
    for p in PREC:
        rows = sub(runs, p)
        f = info["fits"][p]
        L, B = arr(rows, "L_pt"), arr(rows, "B")
        grid = np.linspace(min(L), max(L))
        pts(ax[0, 0], rows, L, arr(rows, "R_ref"))
        ax[0, 0].plot(grid, 100 * exp_predict(f["f"], grid), color=COL[p], label=NAME[p])
        x = np.log10(arr(rows, "T"))
        pts(ax[0, 1], rows, x, B)
        trend(ax[0, 1], x, 100 * B, COL[p], True)
        rows_sm = [r for r in rows if r["sigmoid"]]
        for r in rows_sm:
            s = r["sigmoid"]
            ci = s["profile90"]
            ax[1, 0].vlines(r["L_pt"], 100 * ci[0], 100 * ci[1], color=COL[p], alpha=0.65, lw=1.2)
            pts(ax[1, 0], [r], [r["L_pt"]], [s["A"]])
        pts(ax[1, 1], rows, L, arr(rows, "final_b3b4_p1"))
    ax[0, 0].legend()
    for a in (ax[0, 0], ax[1, 0], ax[1, 1]):
        a.set_xlabel("Pretraining validation NLL")
    ax[0, 0].set(title="(a) Reward at the common RL budget", ylabel="B3–B4 pass@1 (%)")
    ax[0, 1].set(
        title="(b) Local slopes across token budgets",
        xlabel="Pretraining tokens (log₁₀ T)",
        ylabel="Pass@1 gain (pp / RL decade)",
    )
    ax[0, 1].axhline(0, color=INK, ls=":", lw=0.8)
    ax[1, 0].set(title="(c) 10M and 20M ceiling uncertainty", ylabel="Sigmoid ceiling, 90% profile (%)")
    ax[1, 1].set(title="(d) Final evaluation at each run’s own budget", ylabel="B3–B4 pass@1 (%)")
    leg_sizes(ax[1, 1])
    save(
        fig,
        "project_rl_scaling",
        "Pretraining and synchronous RL on chess puzzles",
        f"Reference budget {10 ** info['log10_C_ref']:.2g} RL FLOPs. Online panels use 554 puzzles with one rollout each. Final scores use 555 puzzles with eight rollouts each.\n"
        "Shading is the conditional 95% interval for the token-only mean trend. Ceiling intervals often span most of the admissible range.",
        "fig2_rl_scaling.svg",
    )


def allocation(runs, all_curves, scenario=False):
    fig, ax = plt.subplots(2, 3, figsize=(12.3, 6.9), sharex=True, sharey="col")
    speed = {"bf16": (1, 1), "nvfp4": (2, 2.4)} if scenario else dict.fromkeys(PREC, (1, 1))
    for i, p in enumerate(PREC):
        curves = all_curves[p]
        rows = sub(runs, p)
        x = arr(curves, "budget")
        for sz in ("10m", "20m", "50m"):
            for j, k in enumerate(["reward_", "rho_"]):
                v = np.array([np.nan if c[k + sz] is None else c[k + sz] for c in curves])
                ax[i, j].plot(x, 100 * v, color=SC[sz], lw=1.1, alpha=0.85, label=sz.upper())
        for j, k in enumerate(["reward", "rho", "T_ratio"]):
            a = ax[i, j]
            fac = 100 if j < 2 else 1
            a.plot(x, fac * arr(curves, k), color=INK, lw=1.8, label="Interpolated sizes")
            if "min_" + k in curves[0]:
                a.fill_between(
                    x,
                    fac * arr(curves, "min_" + k),
                    fac * arr(curves, "max_" + k),
                    color=COL[p],
                    alpha=0.18,
                    lw=0,
                )
            a.set(xscale="log", xlabel="BF16-equivalent FLOPs" if scenario else "Total compute (FLOPs)")
        fr = empirical(rows, speeds=speed[p])
        ax[i, 0].step(
            [q[0] for q in fr],
            [q[1] * 100 for q in fr],
            where="post",
            color=COL[p],
            ls=":",
            label="Observed frontier",
        )
        ax[i, 0].set_ylabel(NAME[p] + "\nB3–B4 pass@1 (%)")
        ax[i, 1].set_ylabel("RL budget share (%)")
        ax[i, 2].axhline(1, color="#75848a", ls=":", lw=1)
        ax[i, 2].set_ylabel("T* / Chinchilla-optimal tokens")
    ax[0, 0].legend(fontsize=6, ncol=2)
    for a, t in zip(
        ax[0], ["(a) Reward at fixed budget", "(b) Optimal RL share", "(c) Pretraining allocation"]
    ):
        a.set_title(t)
    save(
        fig,
        "project_sync_frontier" if scenario else "fig04_compute_frontier",
        "Synchronous allocation under assumed throughput"
        if scenario
        else "Compute allocation under the fitted local law",
        (
            "Assumed NVFP4 throughput: 2× pretraining/SFT and 2.4× RL. Shares refer to normalized time. Hardware hours were not measured."
            if scenario
            else "Total FLOPs = 6NT + SFT cost + RL FLOPs. Bands vary the reference anchor. Panel (c) also varies predicted loss by one fit RMSE."
        )
        + "\nOptimization interpolates within the measured size, token and RL-compute ranges. Dotted steps show discrete observations under an at-most budget.",
        "fig3_sync_frontier.svg" if scenario else None,
    )


def epsilon_fig(curves):
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.1), sharey=True)
    for a, p in zip(ax, PREC):
        rs = curves[p]
        x = arr(rs, "budget")
        for key, alpha in [("005", 0.14), ("001", 0.33)]:
            a.fill_between(
                x,
                100 * arr(rs, "low" + key),
                100 * arr(rs, "high" + key),
                color=COL[p],
                alpha=alpha,
                label="Within " + ("0.5" if key == "005" else "0.1") + " pp",
            )
        a.plot(x, 100 * arr(rs, "rho"), color=INK, label="Argmax")
        a.set(xscale="log", title=NAME[p], xlabel="Total compute (FLOPs)", ylabel="RL compute share (%)")
        a.legend()
    save(
        fig,
        "fig19_allocation_sensitivity",
        "How precisely does the law locate the best RL share?",
        "Shading spans the minimum to maximum RL fraction among supported allocations within the stated absolute reward tolerance.",
    )


def training_figs(pt, runs):
    history = csv_rows(OUT / "pretrain_history.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for p, a in zip(PREC, ax):
        rows = sub(pt, p)
        for sz in SIZES:
            r = [v for v in rows if v["size"] == sz]
            a.scatter(
                arr(r, "T") / 1e9,
                arr(r, "L_pt"),
                marker=MARK[sz],
                color=SC[sz],
                s=23,
                label=sz.upper(),
                zorder=3,
            )
        for branch in sorted(set(r["branch"] for r in history)):
            vs = [r for r in history if r["branch"] == branch]
            is_bf = "bf16-check" in branch
            if (p == "bf16") != is_bf:
                continue
            c = SC[vs[0]["size"]]
            main = vs[0]["stage"] == "mainline"
            a.plot(
                [float(q["tokens"]) / 1e9 for q in vs],
                [float(q["loss"]) for q in vs],
                color=c,
                lw=1.1 if main else 0.7,
                ls="-" if main else "--",
                alpha=0.82,
            )
        a.set(
            title=NAME[p],
            xscale="log",
            xlabel="Pretraining tokens (billions)",
            ylabel="Validation NLL (nats)",
            ylim=(0.45, 1.05),
        )
        a.legend(ncol=2)
    save(
        fig,
        "pretraining_curves",
        "Pretraining histories and annealed checkpoints",
        "Dots show the 44 checkpoint evaluations. Solid lines are archived mainline evaluations, dashed segments are anneals. The loss axis focuses on late training.\n"
        "The lone BF16 history is a separate local 10M cosine control. The 27 Pavel BF16 checkpoints supply endpoints only.",
    )
    fig, ax = plt.subplots(2, 3, figsize=(11.4, 6.6), sharex=True, sharey="col")
    data = csv_rows(OUT / "validation.csv")
    for i, p in enumerate(PREC):
        for sz in ("10m", "20m", "50m"):
            rs = sorted([r for r in sub(runs, p) if r["size"] == sz], key=lambda r: r["T"])
            for r, ls in zip(rs, [":", "--", "-"]):
                d = [q for q in data if q["name"] == r["name"] and int(q["step"]) > 0]
                for j, key in enumerate(
                    ["train_reward_50step_mean", "response_tokens_50step_mean", "rollout_nll_50step_mean"]
                ):
                    ax[i, j].plot(
                        [int(q["step"]) for q in d], [float(q[key]) for q in d], ls, color=SC[sz], lw=1.25
                    )
            ax[i, 0].plot([], [], color=SC[sz], label=sz.upper())
        ax[i, 0].legend(ncol=3, fontsize=7)
        for j, a in enumerate(ax[i]):
            a.set_xlabel("Learner updates")
            a.set_ylabel(
                NAME[p] + "\n" + ["Training reward", "Response tokens", "Sampled policy NLL (nats)"][j]
            )
    for a, t in zip(ax[0], ["Puzzle solve rate", "Multi-turn response length", "Rollout token surprisal"]):
        a.set_title(t)
    save(
        fig,
        "training_diagnostics",
        "What the training logs measure during RL",
        "Means over consecutive 50-update blocks. Dotted, dashed and solid lines are the short, medium and long pretraining budgets within each size.\n"
        "Response length includes environment tokens. Surprisal is over sampled policy tokens. Figs. 22 and 25 require trace- and move-specific measurements.",
    )


def overview(runs):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    a = axes[0]
    a.axis("off")
    for y, label, desc in [
        (0.84, "Human games", "44 pretrained checkpoints"),
        (0.51, "Reasoning-trace SFT", "18 initial policies"),
        (0.18, "Synchronous GRPO", "18 trajectories, 600–1,000 updates"),
    ]:
        a.text(0.07, y, label, transform=a.transAxes, fontsize=12, weight="semibold")
        a.text(0.07, y - 0.095, desc, transform=a.transAxes, fontsize=9, color="#4b6270")
        if y > 0.2:
            a.annotate(
                "",
                xy=(0.08, y - 0.24),
                xytext=(0.08, y - 0.13),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="#8c9fa7"),
            )
    for p in PREC:
        rows = sub(runs, p)
        pts(axes[1], rows, arr(rows, "L_pt"), arr(rows, "R_ref"))
        for r in rows:
            axes[2].plot(
                TIERS,
                [100 * r["full_eval"][f"val-chess/{k}/pass@1"] for k in TIERS],
                color=COL[p],
                alpha=0.27,
                lw=1,
            )
        axes[2].plot([], [], color=COL[p], label=NAME[p])
    axes[1].set(
        title="Reward at common RL compute", xlabel="Pretraining validation NLL", ylabel="B3–B4 pass@1 (%)"
    )
    axes[2].set(title="Final solve rates by difficulty", ylabel="Pass@1 (%)", xlabel="Puzzle tier")
    axes[2].legend()
    save(
        fig,
        "fig01_overview",
        "The chess pretraining-to-RL sweep",
        "Observed precision comparison. Final tier outcomes are available for both precisions. Move-policy changes require per-position legal-move scores.",
    )


def puzzle():
    fig, (a, move) = plt.subplots(1, 2, figsize=(8, 4.7), gridspec_kw={"width_ratios": [1.15, 1]})
    fen = "2r3k1/1p4p1/p4p1p/4bQ2/Pq6/1P1R2P1/3R2PP/7K"
    glyph = dict(zip("KQRBNPkqrbnp", "♚♛♜♝♞♟♚♛♜♝♞♟"))
    import matplotlib.patheffects as pe

    for i, rank in enumerate(fen.split("/")):
        x = 0
        for ch in rank:
            if ch.isdigit():
                x += int(ch)
                continue
            txt = a.text(
                x,
                7 - i,
                glyph[ch],
                fontsize=23,
                color="white" if ch.isupper() else "#24313a",
                ha="center",
                va="center",
            )
            txt.set_path_effects([pe.withStroke(linewidth=1.3, foreground="#36474e")])
            x += 1
    from matplotlib.colors import ListedColormap

    a.imshow(
        np.indices((8, 8)).sum(axis=0) % 2,
        origin="lower",
        cmap=ListedColormap(["#9bb8af", "#f4efde"]),
        zorder=-1,
    )
    a.annotate(
        "",
        xy=(2, 0.15),
        xytext=(2, 6.65),
        arrowprops=dict(arrowstyle="-|>", color="#a13f24", lw=2, alpha=0.8),
    )
    a.grid(False)
    a.set_xticks(range(8), list("abcdefgh"))
    a.set_yticks(range(8), range(1, 9))
    a.spines[:].set_visible(False)
    move.axis("off")
    move.text(0.05, 0.9, "Black to move", fontsize=15, weight="semibold")
    move.text(0.05, 0.76, "Black policy", weight="bold")
    move.text(0.60, 0.76, "Environment", weight="bold")
    for i, (b, w) in enumerate(
        [("34… Rc1+", "35. Rd1"), ("35… Qe1+", "36. Rxe1"), ("36… Rxe1+", "37. Qf1"), ("37… Rxf1#", "")]
    ):
        move.text(0.05, 0.62 - i * 0.145, b, fontsize=13)
        move.text(0.60, 0.62 - i * 0.145, w, fontsize=13)
    save(
        fig,
        "fig07_puzzle",
        "A verifiable four-move chess puzzle",
        "Position and solution from paper Fig. 7. Both precisions use the same task. The puzzle earns reward 1 when every player move is correct.",
    )


def trajectories(runs):
    fig, ax = plt.subplots(3, 2, figsize=(10.2, 8.5), sharey="row")
    for i, sz in enumerate(("10m", "20m", "50m")):
        for j, p in enumerate(PREC):
            a = ax[i, j]
            rs = sorted([r for r in sub(runs, p) if r["size"] == sz], key=lambda r: r["T"])
            for r, c in zip(rs, ["#748a9c", "#9a7241", "#334657"]):
                x = arr(r["traj"], "log10_C")
                y = arr(r["traj"], "b3b4")
                a.plot(x, 100 * y, ".", ms=4, color=c, alpha=0.77)
                a.plot(
                    x, 100 * (r["R_ref"] + r["B"] * (x - r["ref"])), color=c, label=f"{r['T'] / 1e9:.2f}B"
                )
            a.set(
                title=f"{NAME[p]}   ·   {sz.upper()}",
                xlabel="Cumulative RL compute (log₁₀ FLOPs)",
                ylabel="B3–B4 pass@1 (%)",
            )
            a.legend(ncol=3, fontsize=7)
    save(
        fig,
        "rl_trajectories",
        "Observed validation rewards and per-run RL slopes",
        "Each dot is one scheduled evaluation. Each line is OLS through that run’s post-transient observations. The SFT baseline is at zero RL FLOPs.",
    )


def card_scores():
    rows = csv_rows(OUT / "bf16_model_cards.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 4), sharex=True)
    for a, k in zip(ax, (1, 16)):
        for sz in SIZES:
            d = sorted(
                [v for v in rows if v["size"] == sz and v[f"B0_pass{k}_pct"]],
                key=lambda v: int(v["tokens"]),
            )
            a.plot(
                [int(v["tokens"]) / 1e9 for v in d],
                [float(v[f"B0_pass{k}_pct"]) for v in d],
                color=SC[sz],
                marker=MARK[sz],
                label=sz.upper(),
                ms=4,
            )
        a.set(
            xscale="log",
            xlabel="Pretraining tokens (billions)",
            ylabel=f"Base pass@{k} (%)",
            title=f"BF16  ·  test_B0  ·  pass@{k}",
        )
    ax[0].legend(ncol=2)
    save(
        fig,
        "bf16_card_b0",
        "Published base-checkpoint puzzle evaluations",
        "Source supplement for Fig. 8. The BF16 cards report test_B0 on 26 checkpoints. No corresponding NVFP4 test_B0 or base B1–B5 evaluations were recorded.",
    )


def measured_isoflops(pt):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), sharex=True, sharey=True)
    budgets = [1e17, 2.3e17, 3.6e17, 7.5e17, 1.1e18]
    for ax, precision in zip(axes, PREC):
        optima, ratio_twenty = [], []
        for budget, color in zip(budgets, plt.get_cmap("viridis")(np.linspace(0.12, 0.86, len(budgets)))):
            sizes, losses = [], []
            for size in SIZES:
                rows = sorted([r for r in sub(pt, precision) if r["size"] == size], key=lambda r: r["T"])
                compute = 6.0 * arr(rows, "N") * arr(rows, "T")
                assert np.all(np.diff(compute) > 0) and compute[0] > 0
                if compute.min() <= budget <= compute.max():
                    sizes.append(rows[0]["N"] / 1e6)
                    losses.append(np.interp(np.log(budget), np.log(compute), arr(rows, "L_pt")))
            if len(sizes) >= 2:
                ax.plot(sizes, losses, "o-", color=color, label=f"{budget / 1e17:g}", ms=4)
                idx = np.argmin(losses)
                optima.append((sizes[idx], losses[idx]))
                reference_size = np.sqrt(budget / 120) / 1e6
                if sizes[0] <= reference_size <= sizes[-1]:
                    reference_loss = np.interp(np.log(reference_size), np.log(sizes), losses)
                    ratio_twenty.append((reference_size, reference_loss))
                ax.scatter(
                    sizes[idx],
                    losses[idx],
                    marker="*",
                    s=95,
                    color=color,
                    edgecolor=INK,
                    linewidth=0.6,
                    zorder=4,
                )
        ax.plot(*zip(*optima), color=INK, linewidth=1, label="Best measured size")
        if ratio_twenty:
            ax.plot(*zip(*ratio_twenty), color=INK, ls="--", marker="+", lw=1, label="T / N = 20")
        ax.set(
            xscale="log",
            title=NAME[precision],
            xlabel="Parameters (millions)",
            ylabel="Validation NLL (nats)",
        )
        ax.set_xticks([5, 10, 20, 50], ["5", "10", "20", "50"])
        ax.legend(title="Budget (10¹⁷ FLOPs)", ncol=2, fontsize=7, title_fontsize=8)
    save(
        fig,
        "fig08_empirical_isoflops",
        "IsoFLOP sections through measured losses",
        "Each colored section interpolates loss in log tokens between checkpoints at each size. Stars connect the sizes with the lowest interpolated loss. The T / N = 20 reference interpolates in log size where the section brackets that allocation.",
    )
