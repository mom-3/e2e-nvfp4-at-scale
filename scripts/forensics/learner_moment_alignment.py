"""Signed projection update alignment with the saved, bias-corrected Adam first moment.

CPU-only. Uses the four recovered learner checkpoints and the independently validated
last-step parameter ordering, master norms, native-grid norms and first-moment norms
from saved_learner.py. The first moment is a gradient EMA, not a loss gradient at T-1.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from saved_learner import OUT, check_oracle_source, read_checkpoint, sha256_file
from weights import representation, ss


def summarize(rows):
    return {
        "moment_dot": rows.moment_dot.sum(),
        "moment_norm": np.sqrt(rows.moment2.sum()),
        "update_norm": np.sqrt(rows.delta2.sum()),
        "cos_with_moment": rows.moment_dot.sum()
        / np.sqrt(rows.moment2.sum() * rows.delta2.sum()),
        "descent_multiple_vs_master": rows.moment_dot.sum()
        / rows.master_moment_dot.sum(),
        "matrices_descent": int((rows.moment_dot < 0).sum()),
        "matrices_ascent": int((rows.moment_dot > 0).sum()),
        "matrices_zero": int((rows.moment_dot == 0).sum()),
        "code_changed_moment_dot": rows.code_changed_moment_dot.sum(min_count=1),
        "code_unchanged_moment_dot": rows.code_unchanged_moment_dot.sum(min_count=1),
    }


def measure(setting):
    precision, version = setting
    folder = OUT / f"50m_{precision}_lag2" / f"global_step_{version}"
    inventory = json.loads((folder / "inventory.json").read_text())
    path = Path(inventory["input"])
    assert sha256_file(path) == inventory["input_sha256"]
    torch.set_num_threads(1)
    _, ck_precision, t, state = read_checkpoint(path)
    assert ck_precision == precision and t == version
    certified = pd.read_csv(
        folder / "optimizer_layers.csv", float_precision="round_trip"
    )
    late = pd.read_csv(
        folder / "late_steps_layers.csv", float_precision="round_trip"
    ).set_index("layer")
    names = list(state["model"])
    if "lm_head.weight" not in set(certified.layer):
        assert torch.equal(
            state["model"]["lm_head.weight"], state["model"]["model.embed_tokens.weight"]
        )
        names.remove("lm_head.weight")
    assert names == list(certified.layer)
    certified = certified.set_index("layer")
    (group,) = state["optimizer"]["param_groups"]
    assert len(names) == len(group["params"])
    rows = []
    for name, opt_id in zip(names, group["params"]):
        if not name.endswith("_proj.weight"):
            continue
        moment_state = state["optimizer"]["state"][opt_id]
        assert int(moment_state["step"].item()) == t
        mhat = moment_state["exp_avg"].double() / (1 - group["betas"][0] ** t)
        before = state["snapshots"][t - 1][name]
        after = state["model"][name]
        master = after - before
        master_dot = (mhat * master).sum().item()
        m2 = ss(mhat)
        np.testing.assert_allclose(
            m2, certified.loc[name, "moment_power"], rtol=1e-11, atol=0
        )
        np.testing.assert_allclose(
            ss(master), late.loc[name, "master_b2"], rtol=1e-11, atol=0
        )
        q0, code0, *_ = representation(before)
        q1, code1, *_ = representation(after)
        flipped = (code0 != code1).reshape_as(master)
        for grid, d in (
            ("master", master),
            ("bf16", after.bfloat16().float() - before.bfloat16().float()),
            ("nvfp4", q1 - q0),
        ):
            products = mhat * d
            dot = products.sum().item()
            d2 = ss(d)
            if grid == precision:
                np.testing.assert_allclose(
                    d2, late.loc[name, "native_b2"], rtol=1e-11, atol=0
                )
            changed = unchanged = None
            if grid == "nvfp4":
                changed = products[flipped].sum().item()
                unchanged = products[~flipped].sum().item()
                np.testing.assert_allclose(
                    changed + unchanged, dot, rtol=1e-10, atol=1e-21
                )
            rows.append(
                {
                    "precision": precision,
                    "step": version,
                    "layer": name,
                    "grid": grid,
                    "n": d.numel(),
                    "moment_dot": dot,
                    "master_moment_dot": master_dot,
                    "moment2": m2,
                    "delta2": d2,
                    "cos_with_moment": dot / (m2 * d2) ** 0.5 if d2 else np.nan,
                    "descent_multiple_vs_master": dot / master_dot,
                    "code_changed_moment_dot": changed,
                    "code_unchanged_moment_dot": unchanged,
                }
            )
    assert len(rows) == 84 * 3
    return rows


def main():
    check_oracle_source()
    settings = [("bf16", 550), ("bf16", 600), ("nvfp4", 350), ("nvfp4", 400)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = pd.DataFrame([r for chunk in pool.map(measure, settings) for r in chunk])
    totals = []
    for (precision, step, grid), matrices in rows.groupby(
        ["precision", "step", "grid"], sort=False
    ):
        totals.append(
            {
                "precision": precision,
                "step": step,
                "grid": grid,
                "is_native": grid == precision,
                "elements": int(matrices.n.sum()),
                **summarize(matrices),
            }
        )
    summary = pd.DataFrame(totals)
    rows.to_csv(OUT / "adam_moment_alignment_layers.csv", index=False)
    summary.to_csv(OUT / "adam_moment_alignment.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
