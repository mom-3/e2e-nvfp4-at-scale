"""Paper equations in reward fractions, physical FLOPs, parameter counts and token exposures."""

import csv
import json

import numpy as np
from scipy.optimize import minimize, minimize_scalar, nnls
from scipy.special import expit
from scipy.stats import linregress, spearmanr, t as student_t

from extract import RESULTS, OUT, TIERS, read

PREC = ("bf16", "nvfp4")
SIZES = ("5m", "10m", "20m", "50m")


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


SFT_TOKENS = 3 * sum(int(r["input_tokens"]) for r in csv_rows(OUT / "sft_token_counts.csv"))


def params(card, vocab, tied):
    """Qwen3 dense blocks, two RMSNorms, Q/K norms, final norm and vocabulary matrices."""
    layers, h, mlp, q, kv, head = (
        int(card[k])
        for k in (
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
        )
    )
    per_block = 2 * h * (q + kv) * head + 3 * h * mlp + 2 * h + 2 * head
    return layers * per_block + h + (1 if tied else 2) * vocab * h


def pre_sft_cost(r):
    return 6 * (r["N"] * r["T"] + r["N_post"] * SFT_TOKENS)


def load_data():
    pt = []
    cards = {r["checkpoint"]: r for r in csv_rows(OUT / "bf16_model_cards.csv")}
    post = {r["name"]: r for r in csv_rows(OUT / "sft_configs.csv")}
    for r in read(RESULTS / "pavel_bf16_val_loss_27.json"):
        card = cards[r["ckpt"]]
        pt.append(
            dict(
                size=r["size"],
                precision="bf16",
                N=params(card, 81, card["tied"] == "True"),
                label=r["tokens"],
                T=int(card["tokens"]),
                L_pt=r["val_loss"],
            )
        )
    for r in csv_rows(OUT / "nvfp4_budgets.csv"):
        if r["schedule"] == "linear":
            pt.append(
                dict(
                    size=r["size"],
                    precision="nvfp4",
                    N=params(r, int(r["vocab"]), r["tied"] == "True"),
                    label=r["label"],
                    T=float(r["total_tokens"]),
                    L_pt=float(r["loss"]),
                )
            )
    assert [sum(r["precision"] == p for r in pt) for p in PREC] == [27, 17]
    checkpoints = {(r["precision"], r["size"], float(r["label"][:-1])): r for r in pt}
    assert len(checkpoints) == 44
    data = csv_rows(OUT / "validation.csv")
    runs = []
    for m in read(RESULTS / "sft_manifest_18.json")["checkpoints"]:
        name = m["name"]
        r = dict(checkpoints[m["precision"], m["size"], float(name.split("_")[1][:-1])], name=name)
        assert abs(r["L_pt"] - m["pretrain_val_loss"]) < 0.00006
        e = read(RESULTS / "stage1_sync_rl" / name / "full_eval.json")
        cfg = post[name]
        r["N_post"] = params(cfg, int(cfg["vocab"]), cfg["tied"] == "True")
        r["full_eval"] = e["metrics"]
        r["end"] = e["checkpoint_step"]
        points = [a for a in data if a["name"] == name]
        assert [int(a["step"]) for a in points] == list(range(0, r["end"] + 1, 50))
        r["traj"] = []
        for a in points:
            C = 10 * r["N_post"] * int(a["rollout_tokens"])
            hits = [int(a[f"B{k}_hits"]) for k in (3, 4)]
            reward = sum(hits) / 554
            if C == 0:
                r["R0"] = reward
                r["R0_tiers"] = [hits[0] / 267, hits[1] / 287]
            else:
                r["traj"].append(
                    dict(
                        step=int(a["step"]),
                        C_rl=C,
                        log10_C=np.log10(C),
                        b3b4=reward,
                        B3=hits[0] / 267,
                        B4=hits[1] / 287,
                    )
                )
        for metric in ("pass@1", "pass@8"):
            for tiers, label in [(TIERS[:4], "b1b4"), (TIERS[2:4], "b3b4"), (TIERS, "overall")]:
                counts = [e["benchmark"][k]["puzzles"] for k in tiers]
                vals = [e["metrics"][f"val-chess/{k}/{metric}"] for k in tiers]
                r[f"final_{label}_p{metric[-1]}"] = float(np.average(vals, weights=counts))
        runs.append(r)
    return pt, runs


def arr(rows, key):
    return np.array([r[key] for r in rows])


def score(obs, pred):
    obs = np.asarray(obs)
    err = obs - pred
    return dict(
        rmse=float(np.sqrt(np.mean(err**2))),
        mae=float(np.mean(abs(err))),
        r2=1 - float(sum(err**2) / sum((obs - obs.mean()) ** 2)) if np.ptp(obs) > 1e-12 else None,
    )


def chin_loss(p, N, T):
    e, a, b, alpha, beta = p
    return e + a * (N / 1e7) ** (-alpha) + b * (T / 1e9) ** (-beta)


def chin(rows, fixed=None):
    N, T, L = (arr(rows, key) for key in ("N", "T", "L_pt"))

    # Huber on NLL residuals, delta=.01 nat. Scale coefficients for numerical conditioning.
    def obj(p):
        u = chin_loss(p, N, T) - L
        loss = np.where(abs(u) < 0.01, 0.5 * u**2, 0.01 * (abs(u) - 0.005))
        grad = np.array(
            [
                np.ones_like(N),
                (N / 1e7) ** -p[3],
                (T / 1e9) ** -p[4],
                -p[1] * (N / 1e7) ** -p[3] * np.log(N / 1e7),
                -p[2] * (T / 1e9) ** -p[4] * np.log(T / 1e9),
            ]
        )
        return 1e4 * loss.mean(), 1e4 * (grad @ np.clip(u, -0.01, 0.01)) / len(L)

    bounds = [(0, min(L)) if fixed is None else (fixed, fixed), (0, 2), (0, 2), (0.01, 3), (0.01, 3)]
    fits = [
        minimize(
            obj,
            [fixed if fixed is not None else e, 0.15, 0.1, 0.45, 0.6],
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 2000},
        )
        for e in (0.2, 0.36, 0.45)
    ]
    good = [f for f in fits if f.success]
    if not good:
        raise ValueError("Chinchilla optimization failed")
    return min(good, key=lambda f: f.fun).x


def chin_tokens(p, C):
    _, a, b, alpha, beta = p
    # n=N/1e7, d=T/1e9. Solve alpha*a*n^-alpha = beta*b*d^-beta at 6NT=C.
    n = (alpha * a / (beta * b) * (C / 6e16) ** beta) ** (1 / (alpha + beta))
    return C / (6 * n * 1e7)


def expfit(x, y, offset=True, power=False, max_rate=500):
    """Separable nonlinear LS. Parameters are [floor, amplitude at x0, rate, x0]."""
    x = np.asarray(x)
    x0 = min(x)
    dx = np.log(x / x0) if power else x - x0

    def solve(rate):
        v = np.exp(-rate * dx)
        X = np.column_stack([np.ones_like(x), v]) if offset else v[:, None]
        beta, res = nnls(X, y)
        return res**2, (beta[0] if offset else 0.0, beta[-1], rate, x0)

    grid = np.geomspace(0.001, max_rate, 100)
    k = np.argmin([solve(q)[0] for q in grid])
    opt = minimize_scalar(
        lambda q: solve(q)[0],
        bounds=(grid[max(0, k - 1)], grid[min(len(grid) - 1, k + 1)]),
        method="bounded",
    )
    return np.array(solve(opt.x)[1])


def exp_predict(p, x, power=False):
    floor, amplitude, rate, x0 = p
    dx = np.log(np.asarray(x) / x0) if power else np.asarray(x) - x0
    return floor + amplitude * np.exp(-rate * dx)


def design(N, T):
    return np.array(np.broadcast_arrays(np.ones_like(T), np.log10(T), np.log10(N))).T


def joint(rows):
    X = design(arr(rows, "N"), arr(rows, "T"))
    return np.linalg.lstsq(X, arr(rows, "B"), rcond=None)[0]


def fit_run(r, ref, start=50, key="b3b4", stop=None):
    traj = [p for p in r["traj"] if p["step"] >= start and (stop is None or p["step"] <= stop)]
    x, y = arr(traj, "log10_C") - ref, arr(traj, key)
    fit = linregress(x, y)
    return fit.intercept, fit.slope, student_t.ppf(0.975, len(x) - 2) * fit.stderr


def sigmoid_diagnostic(r, rng):
    """Eq. (5), fixed R0, binomial-variance WLS, with a shape grid and 500 refits."""
    x, y = arr(r["traj"], "log10_C"), arr(r["traj"], "b3b4")
    floor = r["R0"]
    # Include a wide range of nearly flat, transitional and saturated shapes.
    centers, steepness = np.meshgrid(np.linspace(x.min() - 3, x.max() + 3, 91), np.geomspace(0.1, 30, 35))
    shapes = expit(steepness.ravel()[:, None] * (x - centers.ravel()[:, None]))
    q = (554 * y + 0.5) / 555
    weights = 554 / (q * (1 - q))
    denom = (shapes**2) @ weights

    def fit(Y):
        cross = shapes @ (weights[:, None] * (Y - floor))
        heights = np.clip(cross / denom[:, None], 0, 1 - floor)
        idx = (denom[:, None] * heights**2 - 2 * heights * cross).argmin(axis=0)
        return idx, heights[idx, np.arange(Y.shape[1])]

    idx, h = fit(y[:, None])
    mu = floor + h[0] * shapes[idx[0]]
    _, boot = fit(rng.binomial(554, mu[:, None], size=(len(x), 500)) / 554)
    # WLS profile over the admissible ceiling, conditional on the same approximate variances.
    grid = np.unique(np.r_[np.linspace(floor, 1, 251), floor + h[0], floor + boot])
    cross = shapes @ (weights * (y - floor))
    err = (denom[:, None] * (grid - floor) ** 2 - 2 * cross[:, None] * (grid - floor)).min(axis=0)
    allowed = grid[err <= err.min() + 2.70554]
    return dict(
        A=float(floor + h[0]),
        boot90=np.quantile(floor + boot, [0.05, 0.95]).tolist(),
        profile90=[float(allowed.min()), float(allowed.max())],
        mid=float(centers.ravel()[idx[0]]),
        steepness=float(steepness.ravel()[idx[0]]),
        fit=mu.tolist(),
    )


def analyse():
    pt, runs = load_data()
    lo = max(r["traj"][0]["log10_C"] for r in runs)
    hi = min(r["traj"][-1]["log10_C"] for r in runs)
    assert lo < hi
    ref = (lo + hi) / 2
    rng = np.random.default_rng(260716097)
    for r in runs:
        r["R_ref"], r["B"], r["B_half95"] = fit_run(r, ref)
        r["sigmoid"] = sigmoid_diagnostic(r, rng) if r["size"] != "50m" else None
        r["A_inf"] = None  # No B1–B4 series for the G.6 ceiling.
    fits = {}
    for prec in PREC:
        sub = [r for r in runs if r["precision"] == prec]
        train = [r for r in pt if r["precision"] == prec]
        L, Y, T, N, B = (arr(sub, k) for k in ("L_pt", "R_ref", "T", "N", "B"))
        f = expfit(L, Y)
        g = joint(sub)
        c = chin(train)
        fscore = score(Y, exp_predict(f, L))
        gscore = score(B, design(N, T) @ g)
        fit = dict(
            chin=c.tolist(),
            chin_fixed=chin(train, 0.412).tolist(),
            f=f.tolist(),
            floor=expfit(L, arr(sub, "R0"), False).tolist(),
            g_params=g.tolist(),
            f_r2=fscore["r2"],
            f_rmse=fscore["rmse"],
            f_spearman=spearmanr(L, Y).statistic,
            f_params=[f[0], f[1] * np.exp(f[2] * f[3]), f[2]],
            g_r2=gscore["r2"],
            g_rmse=gscore["rmse"],
        )
        for r in sub:
            train_fold = [v for v in sub if v is not r]
            ff = expfit(arr(train_fold, "L_pt"), arr(train_fold, "R_ref"))
            gg = joint(train_fold)
            xx = arr(r["traj"], "log10_C") - ref
            slope = design(r["N"], r["T"]) @ gg
            for mode, loss in [("observed", r["L_pt"]), ("chinchilla", chin_loss(c, r["N"], r["T"]))]:
                preds = exp_predict(ff, loss) + slope * xx
                r["loo_" + mode] = dict(values=preds.tolist(), **score(arr(r["traj"], "b3b4"), preds))
        fits[prec] = fit
    return pt, runs, dict(log10_C_ref=ref, overlap=[lo, hi], fits=fits)


def store_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
