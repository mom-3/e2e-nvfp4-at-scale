"""Real GRPO checkpoint controls for scale movement, recrossing and path-length accounting."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from fetch import CACHE
from saved_learner import OUT, full_parameter_set, read_checkpoint, whole_delta
from scale_intervention import decode, fixed_codes
from weights import representation, ss
from pathlib import Path


def scale_changes(k, before, after, version0, version1):
    x, y = before[k], after[k]
    a, c, s, o, _ = representation(x)
    b, d, t, u, _ = representation(y)
    a = a.reshape(-1, 16)
    b = b.reshape_as(a)
    fixed = fixed_codes(y, s, o)
    step = (y - x).reshape_as(a)
    rows = []
    live = d != c
    held = fixed != c
    for mode, value in [
        ("live", b),
        ("hold_scales", decode(fixed, s, o)),
        ("hold_codes", decode(c, t, u)),
    ]:
        diff = value - a
        rows.append(
            dict(
                layer=k,
                start=version0,
                end=version1,
                mode=mode,
                n=x.numel(),
                master2=ss(step),
                effective2=ss(diff),
                dot=(step.double() * diff).sum().item(),
                live_flip=int(live.sum()),
                held_flip=int(held.sum()),
                live_only=int((live & ~held).sum()),
                held_only=int((~live & held).sum()),
                on_e4_change2=ss(diff * (s != t)),
                on_code_change2=ss(diff * live),
            )
        )
    return rows


def scale_totals(frame):
    rows = []
    for idx, d in frame.groupby(["start", "end", "mode"]):
        a = d.sum(numeric_only=True)
        rows.append(
            dict(
                start=idx[0],
                end=idx[1],
                mode=idx[2],
                amplification=np.sqrt(a.effective2 / a.master2),
                cosine=a["dot"] / np.sqrt(a.master2 * a.effective2),
                live_only_given_live=a.live_only / a.live_flip,
                held_only_given_held=a.held_only / a.held_flip,
                energy_on_e4_change=a.on_e4_change2 / a.effective2,
                energy_on_code_change=a.on_code_change2 / a.effective2,
            )
        )
    return pd.DataFrame(rows)


def recrossing(k, ring, version):
    weights = [ring[i][k] for i in range(version - 2, version + 1)]
    w0, w1, w2 = [w.reshape(-1, 16) for w in weights]
    _, c0, s0, o0, _ = representation(weights[0])
    _, c1, s1, o1, _ = representation(weights[1])
    _, c2, s2, o2, _ = representation(weights[2])
    flips = (c1 != c0) & (c2 == c0)
    opposite = ((w1 > w0) & (w2 < w1)) | ((w1 < w0) & (w2 > w1))
    block_changed = (s0 != s1) | (s1 != s2)
    cf1 = fixed_codes(weights[1], s0, o0)
    cf2 = fixed_codes(weights[2], s0, o0)
    fixed_revert = (cf1 != c0) & (cf2 == c0)
    return dict(
        layer=k,
        live_revert=int(flips.sum()),
        own_master_reversed=int((opposite & flips).sum()),
        monotone_master=int((~opposite & flips).sum()),
        within_e4_change=int((block_changed & flips).sum()),
        tensor_scale_ever_changed=bool(o0 != o1 or o1 != o2),
        hold_scales_reverts=int(fixed_revert.sum()),
        both_live_and_held_revert=int((fixed_revert & flips).sum()),
    )


def log_path(run, version, sft, ring, names, out):
    paths = [
        CACHE / "stage2" / run / "metrics.jsonl",
        CACHE / "stage2_learners/receipts" / (run + ".latest.jsonl"),
        CACHE / "stage2_learners/receipts" / (run + ".metrics.jsonl"),
    ]
    for path in paths:
        if not path.exists():
            continue
        records = {}
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[row["step"]] = row
        if all(i in records for i in range(1, version + 1)):
            break
    else:
        return
    rates = np.array([records[i]["actor/weight_drift_rel_l2"] for i in range(1, version + 1)])
    matches = []
    for i in [version - 1, version]:
        relative = whole_delta(ring[i - 1], ring[i], names)["all_relative_master_l2"]
        matches.append(
            dict(
                step=i,
                array=relative,
                log=rates[i - 1],
                relative_error=abs(relative / rates[i - 1] - 1),
            )
        )
    start_norm = np.sqrt(sum(ss(sft[k]) for k in names))
    # The norm of W_{i-1} is between ||W0|| times the prefixes of
    # prod(1-r) and prod(1+r). Sum per-step bounds on the actual travel.
    lower = start_norm * np.dot(rates, np.r_[1.0, np.cumprod(1 - rates[:-1])])
    upper = start_norm * np.dot(rates, np.r_[1.0, np.cumprod(1 + rates[:-1])])
    actual = whole_delta(sft, ring[version], names)["all_master_l2"]
    data = dict(
        run=run,
        step=version,
        source=str(path),
        last_drift_checks=matches,
        all_master_displacement=actual,
        all_master_path_lower=lower,
        all_master_path_upper=upper,
        net_over_path_lower=actual / upper,
        net_over_path_upper=actual / lower,
    )
    (out / "logged_path.json").write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run, prec, step, state = read_checkpoint(args.checkpoint)
    base = CACHE / f"50m_9.2B_{prec}" / "sft"
    sft = load_file(base / "model.safetensors")
    names = full_parameter_set(
        state["model"], sft, json.loads((base / "config.json").read_text())["tie_word_embeddings"]
    )
    out = OUT / run / f"global_step_{step}"
    out.mkdir(exist_ok=True, parents=True)
    ring = state["snapshots"]
    log_path(run, step, sft, ring, names, out)
    if prec != "nvfp4":
        return
    scale_rows = []
    recross = []
    for k in names:
        if k.endswith("_proj.weight"):
            for t0, before in [(0, sft), (step - 1, ring[step - 1])]:
                scale_rows.extend(scale_changes(k, before, ring[step], t0, step))
            recross.append(recrossing(k, ring, step))
    frame = pd.DataFrame(scale_rows)
    frame.to_csv(out / "grid_controls_layers.csv", index=False)
    scale_totals(frame).to_csv(out / "grid_controls.csv", index=False)
    pd.DataFrame(recross).to_csv(out / "code_recrossings.csv", index=False)


if __name__ == "__main__":
    main()
