#!/usr/bin/env python3
"""Regenerate the complete offline analysis. Requires NumPy, SciPy, Matplotlib."""

import argparse
import itertools
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import linregress, spearmanr, t as student_t

from analysis import (
    PREC,
    OUT,
    RESULTS,
    analyse,
    arr,
    fit_run,
    chin,
    chin_loss,
    score,
    store_json,
    expfit,
    exp_predict,
    joint,
    design,
)
from extract import write_csv
from frontier import optimize, reference_variant
import plots


def diagnostics(pt, runs, info):
    rows, loo, ptfits, folds = [], [], [], []
    ref = info["log10_C_ref"]
    for p in PREC:
        sub = plots.sub(runs, p)
        T, N = arr(sub, "T"), arr(sub, "N")
        for mode in ("observed", "chinchilla"):
            y = np.concatenate([arr(r["traj"], "b3b4") for r in sub])
            pred = np.concatenate([r["loo_" + mode]["values"] for r in sub])
            loo.append(dict(precision=p, mode="LOO " + mode, **score(y, pred)))
            good = [r for r in sub if all(0 <= v <= 1 for v in r["loo_" + mode]["values"])]
            if len(good) < len(sub):
                y = np.concatenate([arr(r["traj"], "b3b4") for r in good])
                pred = np.concatenate([r["loo_" + mode]["values"] for r in good])
                loo.append(dict(precision=p, mode="LOO " + mode + " physical folds only", **score(y, pred)))
        for r in sub:
            train = [s for s in sub if s is not r]
            for cap in (30, 60, 100, 500):
                ff = expfit(arr(train, "L_pt"), arr(train, "R_ref"), max_rate=cap)
                folds.append(
                    dict(
                        name=r["name"],
                        rate_cap=cap,
                        fitted_rate=ff[2],
                        heldout_loss=r["L_pt"],
                        min_training_loss=min(arr(train, "L_pt")),
                        predicted_ref=exp_predict(ff, r["L_pt"]),
                    )
                )
        for sz in ("10m", "20m", "50m"):
            train = [r for r in sub if r["size"] != sz]
            test = [r for r in sub if r["size"] == sz]
            # Appendix G.3.1 holds this size out at every stage, including pretraining.
            held_size_surface = chin([r for r in pt if r["precision"] == p and r["size"] != sz])
            ff = expfit(arr(train, "L_pt"), arr(train, "R_ref"))
            gg = joint(train)
            y = np.concatenate([arr(r["traj"], "b3b4") for r in test])
            for mode in ("observed", "chinchilla"):
                pred = []
                for r in test:
                    loss = r["L_pt"] if mode == "observed" else chin_loss(held_size_surface, r["N"], r["T"])
                    pred.extend(
                        exp_predict(ff, loss)
                        + (design(r["N"], r["T"]) @ gg) * (arr(r["traj"], "log10_C") - ref)
                    )
                loo.append(dict(precision=p, mode="LMSO " + sz + " " + mode, **score(y, np.array(pred))))
        for tag, start, stop in [
            ("primary", 50, None),
            ("exclude50", 100, None),
            ("from200", 200, None),
            ("same600", 50, 600),
            ("common_compute", 50, None),
            ("tier_macro", 50, None),
            ("nominal_tokens", 50, None),
            ("omit10m", 50, None),
        ]:
            keep = [r for r in sub if tag != "omit10m" or r["size"] != "10m"]
            B = []
            for r in keep:
                traj = r["traj"]
                if tag == "common_compute":
                    traj = [q for q in traj if info["overlap"][0] <= q["log10_C"] <= info["overlap"][1]]
                if tag == "tier_macro":
                    traj = [dict(q, b3b4=(q["B3"] + q["B4"]) / 2) for q in traj]
                B.append(fit_run(dict(r, traj=traj), ref, start=start, stop=stop)[1])
            N, T = arr(keep, "N"), arr(keep, "T")
            if tag == "nominal_tokens":
                T = np.array([float(r["label"][:-1]) * 1e9 for r in keep])
            X = design(N, T)
            x = np.log10(T)
            B = np.array(B)
            m = linregress(x, B)
            g = np.linalg.lstsq(X, B, rcond=None)[0]
            ci = m.stderr * student_t.ppf(0.975, len(x) - 2)
            ses = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * sum((B - X @ g) ** 2) / (len(x) - 3))
            joint_ci = student_t.ppf(0.975, len(x) - 3) * ses[1]
            # Exact permutation conditional on size: exchange three token labels within each family.
            perms = [list(itertools.permutations(B[N == n])) for n in np.unique(N)]
            ordered_N = np.argsort(N, kind="stable")
            null = [
                (np.linalg.lstsq(X[ordered_N], np.concatenate(blocks), rcond=None)[0][1])
                for blocks in itertools.product(*perms)
            ]
            perm_p = np.mean(np.abs(null) >= abs(g[1]) - 1e-12)
            rows.append(
                dict(
                    precision=p,
                    window=tag,
                    within_size_permutation_p=perm_p,
                    n=len(x),
                    token=m.slope,
                    low=m.slope - ci,
                    high=m.slope + ci,
                    joint_token=g[1],
                    joint_low=g[1] - joint_ci,
                    joint_high=g[1] + joint_ci,
                    joint_size=g[2],
                    pearson=m.rvalue,
                    spearman=spearmanr(x, B).statistic,
                    negative=sum(B < 0),
                    min_checkpoints=min(
                        sum(
                            (
                                q["step"] >= start
                                and (not stop or q["step"] <= stop)
                                and (
                                    tag != "common_compute"
                                    or info["overlap"][0] <= q["log10_C"] <= info["overlap"][1]
                                )
                            )
                            for q in r["traj"]
                        )
                        for r in keep
                    ),
                )
            )
        train = plots.sub(pt, p)
        for key in ["chin", "chin_fixed"]:
            pars = info["fits"][p][key]
            ptfits.append(
                dict(
                    precision=p,
                    fit=key,
                    E=pars[0],
                    a=pars[1],
                    b=pars[2],
                    alpha=pars[3],
                    beta=pars[4],
                    **score(arr(train, "L_pt"), chin_loss(pars, arr(train, "N"), arr(train, "T"))),
                )
            )
    write_csv(OUT / "slope_sensitivity.csv", rows)
    write_csv(OUT / "validation_scores.csv", loo)
    write_csv(OUT / "pretrain_fits.csv", ptfits)
    write_csv(OUT / "loo_rate_sensitivity.csv", folds)
    # Effective-N comparison assumes identical data term, exponents and floor across precisions.
    n, t, y = arr(pt, "N"), arr(pt, "T"), arr(pt, "L_pt")
    is4 = arr(pt, "precision") == "nvfp4"

    def residual(par):
        a, b, alpha, beta, k = par
        return chin_loss([0.412, a, b, alpha, beta], n * np.where(is4, k, 1), t) - y

    sol = least_squares(
        residual,
        [0.1, 0.15, 0.45, 0.6, 0.8],
        bounds=([0, 0, 0.01, 0.01, 0.05], [2, 2, 3, 3, 3]),
        loss="huber",
        f_scale=0.01,
    )
    assert sol.success
    info["shared_N_sensitivity"] = dict(
        E=0.412, parameters=sol.x.tolist(), RMSE=np.sqrt(np.mean(sol.fun**2))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reextract", action="store_true", help="rebuild validation.csv from ignored local train.log files"
    )
    args = parser.parse_args()
    if args.reextract:
        from extract import main as extract_logs

        extract_logs()
    plots.DEST.mkdir(exist_ok=True, parents=True)
    pt, runs, info = analyse()
    diagnostics(pt, runs, info)
    for r in runs:
        r["ref"] = info["log10_C_ref"]
    plots.overview(runs)
    plots.puzzle()
    plots.pretrain(pt, info["fits"])
    plots.measured_isoflops(pt)
    plots.card_scores()
    plots.training_figs(pt, runs)
    plots.trajectories(runs)
    plots.empirical_fig(runs)
    plots.endpoints(runs)
    plots.scaling(runs, info)
    plots.project_rl(runs, info)
    write_csv(OUT / "model_comparison.csv", plots.sft_and_forms(runs))
    forms = []
    for key in ["b3b4", "B3", "B4"]:
        forms.extend(plots.slope_forms(runs, info, key))
    write_csv(OUT / "slope_models.csv", forms)
    for mode in ("observed", "chinchilla"):
        plots.loo_fig(runs, mode)
    plots.ceilings(runs)
    outputs = []
    for hardware in (False, True):
        family = {}
        for p in PREC:
            rows = plots.sub(runs, p)
            fit = info["fits"][p]
            ref = info["log10_C_ref"]
            speeds = (2, 2.4) if hardware and p == "nvfp4" else (1, 1)
            budgets = np.geomspace(4e16, 4e18, 136)
            best = optimize(rows, fit, ref, budgets, speeds, resolution=2)
            coarse = optimize(rows, fit, ref, budgets, speeds, resolution=1)
            assert [r["budget"] for r in best] == [r["budget"] for r in coarse]
            fine_delta = max(abs(a["reward"] - b["reward"]) for a, b in zip(best, coarse))
            alternatives = [
                optimize(rows, reference_variant(fit, rows, ref, at), at, budgets, speeds, resolution=2)
                for at in info["overlap"]
            ]
            # Fig. 4c also varies the pretraining-loss prediction. Perturb by one fitted
            # RMSE in either direction; this is a sensitivity envelope, not a confidence interval.
            pt_p = plots.sub(pt, p)
            loss_error = score(arr(pt_p, "L_pt"), chin_loss(fit["chin"], arr(pt_p, "N"), arr(pt_p, "T")))[
                "rmse"
            ]
            ratio_limits = np.array(
                [arr(best, "T_ratio"), arr(alternatives[0], "T_ratio"), arr(alternatives[1], "T_ratio")]
            )
            for at in [*info["overlap"], ref]:
                alt = reference_variant(fit, rows, ref, at)
                for shift in [-loss_error, loss_error]:
                    extra = optimize(rows, alt, at, budgets, speeds, resolution=2, loss_shift=shift)
                    ratio_limits = np.vstack([ratio_limits, arr(extra, "T_ratio")])
            for ix, (v, c, left, right) in enumerate(zip(best, coarse, *alternatives)):
                assert v["budget"] == left["budget"] == right["budget"]
                for key in ["reward", "rho", "T_ratio"]:
                    vals = [v[key], left[key], right[key]]
                    v["min_" + key], v["max_" + key] = min(vals), max(vals)
                v["min_T_ratio"], v["max_T_ratio"] = ratio_limits[:, ix].min(), ratio_limits[:, ix].max()
                outputs.append(
                    dict(
                        scenario="throughput" if hardware else "flops",
                        precision=p,
                        coarse_reward=c["reward"],
                        **v,
                    )
                )
            family[p] = best
            print(p, "scenario" if hardware else "FLOPs", "grid Δ reward", fine_delta)
        plots.allocation(runs, family, scenario=hardware)
        if not hardware:
            plots.epsilon_fig(family)
    write_csv(OUT / "frontiers.csv", outputs)
    # Preserve the summary contract used by the existing W&B reader.
    store_json(RESULTS / "stage1_sync_rl_summary.json", dict(info, runs=runs))
    rows = []
    for r in runs:
        s = r["sigmoid"]
        rows.append(
            dict(
                name=r["name"],
                size=r["size"],
                precision=r["precision"],
                T=r["T"],
                N=r["N"],
                N_post=r["N_post"],
                L_pt=r["L_pt"],
                steps=r["end"],
                observations=len(r["traj"]),
                R0=r["R0"],
                R_ref=r["R_ref"],
                B=r["B"],
                B_half95=r["B_half95"],
                final_B3B4=r["final_b3b4_p1"],
                final_overall=r["final_overall_p1"],
                A_B3B4=s["A"] if s else "",
                profile90_lo=s["profile90"][0] if s else "",
                profile90_hi=s["profile90"][1] if s else "",
                bootstrap90_lo=s["boot90"][0] if s else "",
                bootstrap90_hi=s["boot90"][1] if s else "",
            )
        )
    write_csv(OUT / "run_fits.csv", rows)


if __name__ == "__main__":
    main()
