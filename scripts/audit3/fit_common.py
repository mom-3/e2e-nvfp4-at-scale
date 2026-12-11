"""Fit the paper's loss surfaces to complete grids scored by common_loss.py."""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pavel_repro"))
from analysis import OUT, arr, chin, chin_loss, csv_rows, params, score

E_FIXED = 0.412
PARAMS = ("E", "a", "b", "alpha", "beta")
RUNTIME = ("device", "hardware", "torch", "transformers")


def manifest():
    grid = {}
    for r in csv_rows(OUT / "bf16_model_cards.csv"):
        grid["bf16", r["checkpoint"]] = (
            params(r, int(r["vocab_size"]), r["tied"] == "True"),
            int(r["tokens"]),
        )
    for r in csv_rows(OUT / "nvfp4_budgets.csv"):
        if r["schedule"] == "linear":
            grid["nvfp4", r["archive"]] = (
                params(r, int(r["vocab"]), r["tied"] == "True"),
                int(r["total_tokens"]),
            )
    if [sum(p == family for p, _ in grid) for family in ("bf16", "nvfp4")] != [27, 17]:
        raise ValueError("Manifest must identify 27 BF16 and 17 NVFP4 checkpoints")
    return grid


def load_grid(files, shards):
    grid = manifest()
    audit = ROOT / "results/audit3"
    archive = json.loads((audit / "shards.json").read_text())
    pinned = {
        Path(r["member"]).name.split(".")[1]: r["sha256"] for r in archive["members"]
    }
    weights = {
        ("nvfp4", r["source"]): r["sha256"]
        for r in csv_rows(audit / "anneal_smoke.csv")
    }
    datasets, losses = {}, {}
    runtime = None
    if len(set(shards)) != len(shards):
        raise ValueError("Each requested shard must be unique")
    for precision, path in files.items():
        with path.open() as source:
            for line in source:
                r = json.loads(line)
                shard = r["shard"]
                if shard not in shards:
                    continue
                model = precision, r["checkpoint"]
                key = *model, shard
                if r["precision"] != precision or model not in grid or key in losses:
                    raise ValueError(f"Unexpected or duplicate measurement: {key}")
                env = {k: r[k] for k in RUNTIME}
                if (
                    (runtime is not None and env != runtime)
                    or not all(env.values())
                    or env["transformers"] != "4.51.3"
                ):
                    raise ValueError(f"Incompatible evaluator runtime for {key}: {env}")
                runtime = env
                blocks, batches = r["blocks"], r["batches"]
                if (
                    r["complete"] is not True
                    or not 0 < blocks <= 2048
                    or batches != (blocks + 63) // 64
                    or len(r["losses"]) != batches
                    or (shard in pinned and blocks != 1122)
                ):
                    raise ValueError(f"Incomplete evaluation: {key}")
                digest, weight = r["shard_sha256"], r["weight_sha256"]
                if not all(re.fullmatch("[a-f0-9]{64}", d) for d in (digest, weight)):
                    raise ValueError(f"Invalid SHA-256 for {key}")
                dataset = {"sha256": digest, "blocks": blocks, "batches": batches}
                if (
                    pinned.get(shard, digest) != digest
                    or datasets.setdefault(shard, dataset) != dataset
                ):
                    raise ValueError(f"Different data for {key}")
                if weights.setdefault(model, weight) != weight:
                    raise ValueError(f"Different checkpoint weights for {key}")
                loss = r["val_loss"]
                if not all(
                    math.isfinite(x) and x >= 0 for x in r["losses"]
                ) or not math.isclose(
                    loss, sum(r["losses"]) / batches, abs_tol=1e-12, rel_tol=0
                ):
                    raise ValueError(f"Inconsistent batch losses for {key}")
                losses[key] = loss

    missing = {(*model, s) for model in grid for s in shards} - losses.keys()
    if missing:
        raise ValueError(
            f"Missing {len(missing)} checkpoint/shard records, including {min(missing)}"
        )
    if len({d["sha256"] for d in datasets.values()}) != len(shards):
        raise ValueError("Multiple selected shard labels refer to identical data")
    rows = []
    for (precision, name), (n, t) in grid.items():
        shard_means = {s: losses[precision, name, s] for s in shards}
        rows.append(
            {
                "precision": precision,
                "checkpoint": name,
                "N": n,
                "T": t,
                "weight_sha256": weights[precision, name],
                "per_shard": shard_means,
                "L_pt": sum(shard_means.values()) / len(shards),
            }
        )
    return rows, datasets, runtime


def fit(rows):
    per_family = {}
    for family in ("bf16", "nvfp4"):
        group = [r for r in rows if r["precision"] == family]
        per_family[family] = {}
        for name, floor in [("chin", None), ("chin_fixed", E_FIXED)]:
            par = chin(group, floor)
            pred = chin_loss(par, arr(group, "N"), arr(group, "T"))
            per_family[family][name] = dict(
                zip(PARAMS, par), **score(arr(group, "L_pt"), pred)
            )

    n, t, y = (arr(rows, k) for k in ("N", "T", "L_pt"))
    is4 = arr(rows, "precision") == "nvfp4"

    def residual(par):
        return chin_loss([E_FIXED, *par[:4]], n * np.where(is4, par[4], 1), t) - y

    # Same fixed floor, Huber scale, initialization and bounds as reproduce.py.
    sol = least_squares(
        residual,
        [0.1, 0.15, 0.45, 0.6, 0.8],
        bounds=([0, 0, 0.01, 0.01, 0.05], [2, 2, 3, 3, 3]),
        loss="huber",
        f_scale=0.01,
    )
    if not sol.success:
        raise ValueError(sol.message)
    pooled = dict(
        zip([*PARAMS, "N_eff_over_N"], [E_FIXED, *sol.x]),
        rmse=float(np.sqrt(np.mean(sol.fun**2))),
    )
    return per_family, pooled


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bf16", type=Path, help="JSONL from common_loss.py --bf16-grid")
    ap.add_argument("nvfp4", type=Path, help="JSONL for the 17 linear anneals")
    ap.add_argument(
        "--shards",
        nargs="+",
        default=["10733"],
        help="shard IDs or extra-shard paths to average equally",
    )
    args = ap.parse_args()
    rows, shards, runtime = load_grid(
        {"bf16": args.bf16, "nvfp4": args.nvfp4}, args.shards
    )
    per_family, pooled = fit(rows)
    print(
        json.dumps(
            {
                "runtime": runtime,
                "shards": shards,
                "checkpoint_loss": "equal mean of shard means",
                "checkpoints": rows,
                "per_family": per_family,
                "pooled_fixed_floor": pooled,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
