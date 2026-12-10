"""Rebuild the Stage 2 benchmark counts, breadth decomposition and paired uncertainty bounds."""

import argparse
import csv
import json
from itertools import product
from math import comb, isclose, sqrt
from pathlib import Path

import numpy as np
from paired_bounds import bounds
from scipy.optimize import linprog
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
TIERS = ("B1", "B2", "B3", "B4", "B5")
B34 = ("B3", "B4")
TIER_COUNTS = (310, 299, 267, 288, 320)


def write_table(path, rows):
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_endpoints():
    paths = {
        p.parent.name: p
        for p in (ROOT / "results/stage2_async_lag").glob("*/full_eval.json")
    }
    assert len(paths) == 16
    for size, budget in [("50m", "9.2B"), ("20m", "11B")]:
        for precision in ("bf16", "nvfp4"):
            paths[f"{size}_{precision}_lag0"] = (
                ROOT
                / "results/stage1_sync_rl"
                / f"{size}_{budget}_{precision}"
                / "full_eval.json"
            )
    summaries = json.loads((ROOT / "results/stage2_async_lag_summary.json").read_text())
    data = {}
    for run, path in paths.items():
        endpoint = json.loads(path.read_text())
        size, precision, lag = run.split("_")
        lag = int(lag[3:])
        assert endpoint["seed"] == 42 and endpoint["samples_per_puzzle"] == 8
        assert endpoint["lag"] == lag
        metrics = endpoint["metrics"]
        tiers = {}
        for tier, n in zip(TIERS, TIER_COUNTS):
            assert (
                n
                == endpoint["benchmark"][tier]["puzzles"]
                == metrics[f"val-chess/{tier}/puzzles"]
            )
            p1 = metrics[f"val-chess/{tier}/pass@1"]
            p8 = metrics[f"val-chess/{tier}/pass@8"]
            w, c = round(8 * n * p1), round(n * p8)
            assert abs(w - 8 * n * p1) < 1e-8 and abs(c - n * p8) < 1e-8
            assert c <= w <= 8 * c <= 8 * n
            tiers[tier] = (n, w, c)
        for name, selection in [("B34", B34), ("overall", TIERS)]:
            tiers[name] = tuple(map(sum, zip(*(tiers[t] for t in selection))))
        n, w, c = tiers["overall"]
        assert isclose(w / (8 * n), metrics["val-chess/overall/pass@1"])
        assert isclose(c / n, metrics["val-chess/overall/pass@8"])
        expected = (
            summaries["20m_scale_check"][precision][str(lag)]
            if size == "20m"
            else summaries[f"{size}_{precision}"][str(lag)]
        )
        for name in ("B34", "overall"):
            n, w, c = tiers[name]
            assert isclose(w / (8 * n), expected[f"{name.lower()}_pass1"])
            assert isclose(c / n, expected[f"{name.lower()}_pass8"])
        for tier in TIERS:
            n, w, _ = tiers[tier]
            assert isclose(w / (8 * n), expected["tiers_pass1"][tier])
        assert expected["step"] == endpoint["checkpoint_step"]
        data[run] = tiers
    return data


def subsample_bounds(wins, covered, draws):
    """Bounds on covered puzzles in expectation after uniform subsampling of eight stored tries.

    The expected-hit function of wins per puzzle is discrete concave. Concentrating extra
    wins on puzzles at eight gives the minimum. Equalizing counts on hit puzzles gives the maximum.
    """
    if covered == 0:
        return 0.0, 0.0

    def hit(w):
        return 1 - (comb(8 - w, draws) if 8 - w >= draws else 0) / comb(8, draws)

    extra_full, rem = divmod(wins - covered, 7)
    low = (
        extra_full
        + (hit(1 + rem) if rem else 0)
        + (covered - extra_full - bool(rem)) * hit(1)
    )
    q, r = divmod(wins, covered)
    high = (covered - r) * hit(q) + (r * hit(q + 1) if r else 0)
    assert -1e-12 <= low <= high + 1e-9 and high <= covered + 1e-9
    return low, high


def pair_bounds(data, left, right):
    """Pairing is unavailable. Report feasible variance extrema for pass@1 and McNemar P for @8."""
    squared = np.zeros(2)
    max_discord = min_discord = wins_delta = coverage_delta = n = 0
    for tier in B34:
        n_t, wl, cl = data[left][tier]
        _, wr, cr = data[right][tier]
        squared += bounds(n_t, [wl, wr], [cl, cr])
        win_diff, cover_diff = wl - wr, cl - cr
        wins_delta += win_diff
        coverage_delta += cover_diff
        n += n_t
        max_discord += min(cl + cr, 2 * n_t - cl - cr)
        min_discord += abs(cover_diff)
    se_min, se_max = np.sqrt((squared - wins_delta**2 / n) / (64 * n * (n - 1)))

    def mcnemar(d):
        return binomtest((d + coverage_delta) // 2, d, 0.5).pvalue if d else 1

    est = wins_delta / (8 * n)
    return {
        "left": left,
        "right": right,
        "delta_wins": wins_delta,
        "delta_covered": coverage_delta,
        "pass1_delta": est,
        "paired_puzzle_se_min": se_min,
        "paired_puzzle_se_max": se_max,
        "widest_puzzle_wald95_low": est - 1.96 * se_max,
        "widest_puzzle_wald95_high": est + 1.96 * se_max,
        "coverage_mcnemar_p_min": mcnemar(min_discord),
        "coverage_mcnemar_p_max": mcnemar(max_discord),
    }


def interaction_bounds(data, lag):
    """Pairing-relaxed variance bound for the difference of precision gaps across two lags."""
    runs = [
        f"50m_bf16_lag{lag}",
        "50m_bf16_lag0",
        f"50m_nvfp4_lag{lag}",
        "50m_nvfp4_lag0",
    ]
    signs = np.array([1, -1, -1, 1])
    cells = np.array(list(product(range(9), repeat=4)))
    # Counts for each joint pattern can be fractional in this relaxation; the upper variance
    # bound therefore also covers every exact integer table with the observed margins.
    constraints = np.vstack([np.ones(len(cells)), cells.T, (cells > 0).T])
    squared = np.zeros(2)
    feasible_ss = 0
    wdelta = n = 0
    for tier in B34:
        _, wins, covered = zip(*(data[r][tier] for r in runs))
        n_t = data[runs[0]][tier][0]
        margins = np.array([n_t, *wins, *covered])
        cost = (cells @ signs) ** 2
        for j, sign in enumerate([1, -1]):
            res = linprog(
                sign * cost,
                A_eq=constraints,
                b_eq=margins,
                bounds=(0, None),
                method="highs",
            )
            assert res.success
            squared[j] += sign * res.fun
        # A second calculation constructs actual integer puzzle outcomes. Concentrate
        # extra successes among the covered puzzles and align the four signed scores.
        signed_scores = []
        for w, c, sign in zip(wins, covered, signs):
            full, extra = divmod(w - c, 7)
            outcomes = [8] * full + ([1 + extra] if extra else [])
            outcomes += [1] * (c - len(outcomes)) + [0] * (n_t - c)
            assert len(outcomes) == n_t and sum(outcomes) == w
            signed_scores.append(np.sort(sign * np.asarray(outcomes)))
        feasible_ss += np.square(np.sum(signed_scores, axis=0)).sum()
        wdelta += np.dot(wins, signs)
        n += n_t
    se_min, se_max = np.sqrt(
        np.maximum(0, squared - wdelta**2 / n) / (64 * n * (n - 1))
    )
    mean = wdelta / (8 * n)
    feasible_se = sqrt((feasible_ss - wdelta**2 / n) / (64 * n * (n - 1)))
    assert se_min <= feasible_se <= se_max + 1e-12
    return {
        "lag": lag,
        "interaction": mean,
        "paired_se_lower_bound": se_min,
        "paired_se_upper_bound": se_max,
        "outer_puzzle_wald95_low": mean - 1.96 * se_max,
        "outer_puzzle_wald95_high": mean + 1.96 * se_max,
        "feasible_integer_se": feasible_se,
        "feasible_integer_wald95_low": mean - 1.96 * feasible_se,
        "feasible_integer_wald95_high": mean + 1.96 * feasible_se,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/forensics/stage2_lag"
    )
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    data = load_endpoints()
    totals, subsampled, components = [], [], []
    for run, tiers in sorted(data.items()):
        for tier, (n, w, c) in tiers.items():
            totals.append(
                {
                    "run": run,
                    "tier": tier,
                    "puzzles": n,
                    "wins": w,
                    "covered": c,
                    "pass1": w / (8 * n),
                    "pass8": c / n,
                    "wins_per_covered": w / c if c else None,
                }
            )
        for k in range(1, 9):
            vals = (
                np.sum([subsample_bounds(*tiers[t][1:], k) for t in B34], axis=0)
                / tiers["B34"][0]
            )
            subsampled.append(
                {"run": run, "draws": k, "passk_min": vals[0], "passk_max": vals[1]}
            )
        base = run.split("_lag")[0] + "_lag0"
        for tier in [*TIERS, "B34", "overall"]:
            n, w, c = tiers[tier]
            _, bw, bc = data[base][tier]
            if bc == 0 or c == 0:
                continue
            breadth = (c - bc) / n * (w / (8 * c) + bw / (8 * bc)) / 2
            repeat = (w / (8 * c) - bw / (8 * bc)) * (c + bc) / (2 * n)
            assert abs(breadth + repeat - (w - bw) / (8 * n)) < 1e-12
            components.append(
                {
                    "run": run,
                    "reference": base,
                    "tier": tier,
                    "coverage_contribution": breadth,
                    "repeat_contribution": repeat,
                }
            )
    comparisons = [
        ("nvfp4_lag64", "nvfp4_lag0"),
        ("nvfp4_lag64", "nvfp4_lag2"),
        ("nvfp4_lag32", "nvfp4_lag0"),
        ("nvfp4_lag64", "bf16_lag0"),
        ("nvfp4_lag16", "bf16_lag16"),
        ("nvfp4_lag64", "bf16_lag64"),
        ("bf16_lag8", "bf16_lag16"),
        ("bf16_lag0", "bf16_lag16"),
        ("bf16_lag0", "bf16_lag64"),
    ]
    pairs = [pair_bounds(data, "50m_" + a, "50m_" + b) for a, b in comparisons]
    inter = [interaction_bounds(data, k) for k in (2, 4, 8, 16, 32, 64)]
    published = json.loads(
        (ROOT / "results/stage2_async_lag_summary.json").read_text()
    )["interaction_b34_pp"]
    assert all(
        abs(r["interaction"] * 100 - published[str(r["lag"])]) < 0.00051 for r in inter
    )
    for stem, rows in [
        ("endpoint_counts", totals),
        ("subsample_bounds", subsampled),
        ("coverage_decomposition", components),
        ("paired_uncertainty", pairs),
        ("interaction_uncertainty", inter),
    ]:
        write_table(out / f"{stem}.csv", rows)


if __name__ == "__main__":
    main()
