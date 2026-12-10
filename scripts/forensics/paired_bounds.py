"""Sharp finite-sample bounds on paired puzzle-score variance from published marginals."""

import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from fetch import ROOT

OUT = ROOT / "results/forensics"


def bounds(count, wins, covered):
    # x_ij counts puzzles with i BF16 wins and j NVFP4 wins in eight attempts.
    i, j = np.indices((9, 9)).reshape(2, -1)
    matrix = np.stack((np.ones_like(i), i, j, i > 0, j > 0))
    marginals = np.array([count, *wins, *covered])
    objective = (i - j) ** 2
    values = []
    for sign in (1, -1):
        solution = milp(
            sign * objective,
            integrality=np.ones_like(i),
            bounds=Bounds(0, count),
            constraints=LinearConstraint(matrix, marginals, marginals),
            options={"mip_rel_gap": 0},
        )
        assert solution.success, solution.message
        cells = np.rint(solution.x).astype(int)
        assert np.array_equal(matrix @ cells, marginals)
        values.append(int(objective @ cells))
    return values


def main():
    arms = []
    for precision in ("bf16", "nvfp4"):
        path = ROOT / "results/stage1_sync_rl" / ("50m_9.2B_" + precision) / "full_eval.json"
        arms.append(json.loads(path.read_text())["metrics"])
    tiers = {}
    for tier, count in zip(("B1", "B2", "B3", "B4", "B5"), (310, 299, 267, 288, 320)):
        wins = [round(a[f"val-chess/{tier}/pass@1"] * count * 8) for a in arms]
        covered = [round(a[f"val-chess/{tier}/pass@8"] * count) for a in arms]
        tiers[tier] = dict(
            n=count, wins=wins, covered=covered, squared_difference=bounds(count, wins, covered)
        )
    pooled = {}
    for label, names in (("B34", ["B3", "B4"]), ("overall", list(tiers))):
        subset = [tiers[k] for k in names]
        n = sum(t["n"] for t in subset)
        total = sum(t["wins"][0] - t["wins"][1] for t in subset)
        sum_squares = np.sum([t["squared_difference"] for t in subset], axis=0)
        se = np.sqrt((sum_squares - total**2 / n) / (64 * n * (n - 1)))
        point = total / (8 * n)
        pooled[label] = dict(
            gap=point,
            paired_se_bounds=se.tolist(),
            widest_puzzle_wald95=[point - 1.96 * se[1], point + 1.96 * se[1]],
        )
    (OUT / "paired_bounds.json").write_text(
        json.dumps(dict(tiers=tiers, pooled=pooled), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
