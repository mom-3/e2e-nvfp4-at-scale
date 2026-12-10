"""Budget-conserving local optimization for paper Figs. 4 and 19."""

import numpy as np

from analysis import SFT_TOKENS, arr, chin_loss, chin_tokens, exp_predict, expfit, pre_sft_cost


def empirical(sub, k="b3b4", speeds=(1, 1)):
    """Non-dominated discrete observations for budgets at most C."""
    sp, sr = speeds
    points = []
    for r in sub:
        c0 = pre_sft_cost(r) / sp
        if k == "b3b4":
            points.append((c0, r["R0"], r["name"], 0.0))
            for v in r["traj"]:
                c = c0 + v["C_rl"] / sr
                points.append((c, v["b3b4"], r["name"], (v["C_rl"] / sr) / c))
        else:
            rl = r["traj"][-1]["C_rl"] / sr
            points.append((c0 + rl, r[k], r["name"], rl / (c0 + rl)))
    frontier = []
    for point in sorted(points, key=lambda v: (v[0], -v[1])):
        if not frontier or point[1] > frontier[-1][1]:
            frontier.append(point)
    return frontier


def optimize(sub, fit, ref, budgets, speeds=(1, 1), resolution=1, loss_shift=0.0):
    sp, sr = speeds
    ns = np.unique(arr(sub, "N"))
    # Rectangles at each size, intersections of all three measured RL windows.
    # Interpolate their log boundaries only between trained sizes.
    logn = np.unique(
        np.concatenate([np.linspace(a, b, 48 * resolution + 1) for a, b in zip(np.log(ns), np.log(ns[1:]))])
    )
    n = np.exp(logn)[:, None]

    def bound(get):
        vals = [get([r for r in sub if r["N"] == size]) for size in ns]
        return np.exp(np.interp(logn, np.log(ns), np.log(vals)))[:, None]

    tmin = bound(lambda rows: min(arr(rows, "T")))
    tmax = bound(lambda rows: max(arr(rows, "T")))
    rlmin = bound(lambda rows: max(r["traj"][0]["C_rl"] for r in rows))
    rlmax = bound(lambda rows: min(r["traj"][-1]["C_rl"] for r in rows))
    post = bound(lambda rows: rows[0]["N_post"])
    csft = 6 * post * SFT_TOKENS
    fixed = [int(abs(logn - np.log(s)).argmin()) for s in ns]
    records = []
    for budget in budgets:
        # With H = (6NT + Csft)/sp + Crl/sr the intersection gives the exact feasible
        # Crl interval at each N. Include both endpoints and the independent SFT-only recipe.
        a = np.maximum(rlmin, (budget - (6 * n * tmax + csft) / sp) * sr)
        b = np.minimum(rlmax, (budget - (6 * n * tmin + csft) / sp) * sr)
        logrl = np.log(np.maximum(a, 1)) + np.linspace(0, 1, 65 * resolution) * (
            np.log(np.maximum(b, 1)) - np.log(np.maximum(a, 1))
        )
        rl = np.concatenate([np.zeros_like(n), np.exp(logrl)], axis=1)
        tokens = ((budget - rl / sr) * sp - csft) / (6 * n)
        feasible = (tokens >= tmin * (1 - 1e-10)) & (tokens <= tmax * (1 + 1e-10))
        feasible[:, 1:] &= a <= b
        if not feasible.any():
            continue
        safe_t = np.maximum(tokens, 1e7)
        loss = chin_loss(fit["chin"], n, safe_t) + loss_shift
        baseline = exp_predict(fit["floor"], loss)
        g0, gt, gn = fit["g_params"]
        slope = g0 + gt * np.log10(safe_t) + gn * np.log10(n)
        pred = exp_predict(fit["f"], loss) + slope * (np.log10(np.maximum(rl, 1)) - ref)
        reward = np.maximum(baseline, pred)
        reward[:, 0] = baseline[:, 0]
        reward[~feasible] = -np.inf
        ij = np.unravel_index(np.argmax(reward), reward.shape)
        i, j = ij
        top = reward[ij]
        assert (
            0 <= top <= 1
            and abs((6 * n[i, 0] * tokens[ij] + csft[i, 0]) / sp + rl[ij] / sr - budget) < 1e-9 * budget
        )
        frac = rl / sr / budget
        rec = dict(
            budget=budget,
            reward=top,
            rho=frac[ij],
            N=n[i, 0],
            T=tokens[ij],
            C_rl=rl[ij],
            T_ratio=tokens[ij] / chin_tokens(fit["chin"], 6 * n[i, 0] * tokens[ij]),
        )
        for eps, tag in [(0.001, "001"), (0.005, "005")]:
            v = frac[reward >= top - eps]
            rec["low" + tag], rec["high" + tag] = v.min(), v.max()
        for idx, sz in zip(fixed, ("10m", "20m", "50m")):
            j = reward[idx].argmax()
            rec["reward_" + sz] = reward[idx, j] if feasible[idx, j] else None
            rec["rho_" + sz] = frac[idx, j] if feasible[idx, j] else None
        records.append(rec)
    return records


def reference_variant(fit, sub, ref, at):
    y = arr(sub, "R_ref") + arr(sub, "B") * (at - ref)
    return dict(fit, f=expfit(arr(sub, "L_pt"), y))
