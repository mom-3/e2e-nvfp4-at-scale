"""Measure recovered 50M lag-2 GRPO weights, snapshot trajectories and Adam state on CPU.

Use OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. Each input is the local, unchanged
worker learner.pt, inside <run>/global_step_<version>/actor. Supply --previous
to additionally compare two saved optimizer checkpoints on the same lineage.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from fetch import CACHE, ROOT
from tables import summary
from weights import analyze, representation, ss

OUT = ROOT / "results/forensics/stage2_learners"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def check_oracle_source():
    # weights.py was initially used for Stage 1. Require the decoded-weight oracle
    # to implement precisely the same functions in the two pinned deployments.
    def functions(stage):
        filename = CACHE / stage / "llm_tokens/chess/projection_precision.py"
        tree = ast.parse(filename.read_text())
        return {
            s.name: ast.dump(s, include_attributes=False)
            for s in tree.body
            if isinstance(s, ast.FunctionDef)
            and s.name in {"e4mx", "safe_scale", "quantize_eager", "_divide", "restore_sign"}
        }

    first, second = functions("s1"), functions("s2")
    if first != second or len(first) != 5:
        raise ValueError("The deployed weight oracle differs between stages")


def read_checkpoint(path):
    version = int(path.parents[1].name.removeprefix("global_step_"))
    run = path.parents[2].name
    precision = run.split("_")[1]
    state = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    if not (
        run == f"50m_{precision}_lag2"
        and state["version"] == version
        and state["precision"] == precision
        and state["lag"] == 2
        and state.get("rollout_precision", state["precision"]) == precision
    ):
        raise ValueError(f"Checkpoint metadata differ from {run=} {version=}")
    ring = state["snapshots"]
    if set(ring) != set(range(version - 2, version + 1)):
        raise ValueError(f"Unexpected lag buffer versions {sorted(ring)}")
    for name, tensor in state["model"].items():
        if tensor.dtype != torch.float32 or not torch.equal(tensor, ring[version][name]):
            raise ValueError(f"Duplicate latest snapshot differs at {name} or master is not FP32")
    return run, precision, version, state


def full_parameter_set(weights, parent, tied):
    names = list(weights)
    if tied:
        embedding = "model.embed_tokens.weight"
        head = "lm_head.weight"
        if not torch.equal(weights[embedding], weights[head]):
            raise ValueError("Configured tied tensors differ on disk")
        if embedding not in parent:
            parent[embedding] = parent[head]
        names.remove(head)
    if set(names) != (set(parent) - ({"lm_head.weight"} if tied else set())):
        raise ValueError("Saved learner and SFT disagree on parameter names")
    return names


def whole_delta(before, after, names):
    previous = sum(ss(before[k]) for k in names)
    delta = sum(ss(after[k] - before[k]) for k in names)
    return {"all_master_l2": np.sqrt(delta), "all_relative_master_l2": np.sqrt(delta / previous)}


def analyze_transition(precision, before, after, start, end, names, out, spectra):
    label = f"{start}_to_{end}"
    rows = analyze(f"50m_9.2B_{precision}", before, after, label, spectra, (str(start), str(end)))
    frame = pd.DataFrame(rows)
    if len(rows) != 84 or {r["projection"] for r in rows} != {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }:
        raise ValueError("Unexpected projection count or family")
    frame.to_csv(out / f"layers_{label}.csv", index=False)
    aggregate = summary(frame)
    aggregate.update(whole_delta(before, after, names))
    aggregate.update(
        start=start,
        end=end,
        projection_elements=int(frame.n.sum()),
        master_norm_before=np.sqrt(frame.before_w2.sum()),
        master_norm_after=np.sqrt(frame.after_w2.sum()),
        nv_error_before=np.sqrt(frame.before_err2.sum()),
        nv_error_after=np.sqrt(frame.after_err2.sum()),
        native_delta=np.sqrt(frame.actual2.sum()),
        nv_delta=np.sqrt(frame.qd2.sum()),
        aligned_multiple=aggregate["amp"] * aggregate["cos"],
        orthogonal_multiple=aggregate["amp"] * np.sqrt(max(0, 1 - aggregate["cos"] ** 2)),
    )
    families = []
    for family, matrices in frame.groupby("projection"):
        families.append(dict(projection=family, start=start, end=end, **summary(matrices)))
    return aggregate, families


def late_pair(before, middle, after, precision):
    rows = []
    for name, w0 in before.items():
        if not name.endswith("_proj.weight"):
            continue
        w1, w2 = middle[name], after[name]
        q0, c0, _, _, _ = representation(w0)
        q1, c1, _, _, _ = representation(w1)
        q2, c2, _, _, _ = representation(w2)
        d1, d2 = w1 - w0, w2 - w1
        native = (
            (q0, q1, q2)
            if precision == "nvfp4"
            else tuple(w.bfloat16().float() for w in (w0, w1, w2))
        )
        e1, e2 = native[1] - native[0], native[2] - native[1]
        row = dict(
            layer=name,
            n=w0.numel(),
            master_a2=ss(d1),
            master_b2=ss(d2),
            native_a2=ss(e1),
            native_b2=ss(e2),
            master_dot=(d1.double() * d2).sum().item(),
            native_dot=(e1.double() * e2).sum().item(),
        )
        for label, (v0, v1, v2) in [("code", (c0, c1, c2)), ("native", native)]:
            f01 = v0 != v1
            f12 = v1 != v2
            both = f01 & f12
            row.update(
                {
                    f"{label}_first": int(f01.sum()),
                    f"{label}_second": int(f12.sum()),
                    f"{label}_both": int(both.sum()),
                    f"{label}_revert": int((both & (v0 == v2)).sum()),
                }
            )
        rows.append(row)
    frame = pd.DataFrame(rows)
    totals = frame.sum(numeric_only=True)
    aggregate = {
        k: int(v)
        for k, v in totals.items()
        if k == "n" or k.startswith(("code_", "native_")) and not k.endswith(("a2", "b2", "dot"))
    }
    for k in ("master", "native"):
        lengths = np.sqrt(totals[f"{k}_a2"] * totals[f"{k}_b2"])
        aggregate[f"{k}_step_cos"] = totals[f"{k}_dot"] / lengths if lengths else None
    return frame, aggregate


def optimizer_check(state, names):
    version = state["version"]
    (group,) = state["optimizer"]["param_groups"]
    by_id = state["optimizer"]["state"]
    ids = group["params"]
    if len(ids) != len(names) or len(by_id) != len(ids):
        raise ValueError("Optimizer parameters do not cover the deduplicated learner parameters")
    b1, b2 = group["betas"]
    lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
    if not (state["scheduler"].get("_last_lr", [lr]) == [lr] and group.get("initial_lr", lr) == lr):
        raise ValueError("Final-step learning rate cannot be assumed constant")
    rows = []
    for name, i in zip(names, ids):
        p = state["model"][name]
        old = state["snapshots"][version - 1][name]
        opt = by_id[i]
        t = int(opt["step"].item())
        m, v = opt["exp_avg"], opt["exp_avg_sq"]
        if t != version or m.shape != p.shape or v.shape != p.shape or not (v >= 0).all():
            raise ValueError(f"Optimizer-state mismatch at {name}")
        mhat = m.double() / (1 - b1**t)
        rms = (v.double() / (1 - b2**t)).sqrt()
        ratio = mhat / (rms + eps)
        # The decay operation rounds in FP32 before the adaptive update. Comparing
        # against the actual last step validates the optimizer-ID to name mapping.
        decayed = old * (1 - lr * wd)
        expected = (decayed.double() - lr * ratio).float()
        observed = p - old
        rows.append(
            dict(
                layer=name,
                n=p.numel(),
                step=t,
                first_moment_dtype=str(m.dtype),
                second_moment_dtype=str(v.dtype),
                zero_m=int((m == 0).sum()),
                zero_v=int((v == 0).sum()),
                epsilon_dominated=int((rms <= eps).sum()),
                moment_power=ss(mhat),
                second_power=ss(rms),
                unit_update_power=ss(ratio),
                decay_power=ss(decayed - old),
                observed_power=ss(observed),
                predicted_error_power=ss(expected - p),
                unequal_rounded=int((expected != p).sum()),
                master_still=int((p == old).sum()),
            )
        )
    frame = pd.DataFrame(rows)
    if not np.isfinite(frame.select_dtypes("number").to_numpy()).all():
        raise ValueError("Nonfinite optimizer statistics")
    groups = []
    for scope, d in [
        ("all", frame),
        ("projections", frame[frame.layer.str.endswith("_proj.weight")]),
    ]:
        a = d.sum(numeric_only=True)
        groups.append(
            dict(
                scope=scope,
                step=version,
                lr=lr,
                decay=wd,
                beta1=b1,
                beta2=b2,
                eps=eps,
                elements=int(a.n),
                moment_rms=np.sqrt(a.moment_power / a.n),
                grad_rms_ema=np.sqrt(a.second_power / a.n),
                preconditioned_moment_rms=np.sqrt(a.unit_update_power / a.n),
                epsilon_dominated_frac=a.epsilon_dominated / a.n,
                zero_v_frac=a.zero_v / a.n,
                master_still_frac=a.master_still / a.n,
                replay_relative_error=np.sqrt(a.predicted_error_power / a.observed_power),
                replay_bitwise_match=1 - a.unequal_rounded / a.n,
                decay_over_actual=np.sqrt(a.decay_power / a.observed_power),
            )
        )
    return frame, pd.DataFrame(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument(
        "--window-only",
        action="store_true",
        help="Write only the --previous to checkpoint transition, in its own directory",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_oracle_source()
    run, precision, version, state = read_checkpoint(args.checkpoint)
    base = CACHE / f"50m_9.2B_{precision}" / "sft"
    config = json.loads((base / "config.json").read_text())
    sft = load_file(base / "model.safetensors")
    names = full_parameter_set(state["model"], sft, config["tie_word_embeddings"])
    out = OUT / run / f"global_step_{version}"
    out.mkdir(parents=True, exist_ok=True)
    checksum = dict(
        run=run,
        version=version,
        lag=state["lag"],
        input=str(args.checkpoint),
        input_sha256=sha256_file(args.checkpoint),
        input_bytes=args.checkpoint.stat().st_size,
        sft_sha256=sha256_file(base / "model.safetensors"),
        snapshot_versions=sorted(state["snapshots"]),
    )
    previous = None
    if args.previous:
        run2, _, v2, previous = read_checkpoint(args.previous)
        if run2 != run or not v2 < version:
            raise ValueError("The preceding checkpoint must be an earlier version of the same run")
        checksum.update(
            previous_input=str(args.previous), previous_sha256=sha256_file(args.previous)
        )
    if args.window_only:
        if previous is None:
            parser.error("--window-only requires --previous")
        window = out / f"interval_from_{previous['version']}"
        window.mkdir(exist_ok=True)
        (window / "inventory.json").write_text(json.dumps(checksum, indent=2) + "\n")
        spectra = {}
        aggregate, families = analyze_transition(
            precision,
            previous["model"],
            state["model"],
            previous["version"],
            version,
            names,
            window,
            spectra,
        )
        pd.DataFrame([aggregate]).to_csv(window / "transitions.csv", index=False)
        pd.DataFrame(families).to_csv(window / "families.csv", index=False)
        np.savez_compressed(window / "spectra.npz", **spectra)
        return
    (out / "inventory.json").write_text(json.dumps(checksum, indent=2) + "\n")
    opt, opta = optimizer_check(state, names)
    opt.to_csv(out / "optimizer_layers.csv", index=False)
    opta.to_csv(out / "optimizer_summary.csv", index=False)
    ring = state["snapshots"]
    drift, totals = late_pair(ring[version - 2], ring[version - 1], ring[version], precision)
    drift.to_csv(out / "late_steps_layers.csv", index=False)
    (out / "late_steps.json").write_text(json.dumps(totals, indent=2) + "\n")
    spectra = {}
    pairs = [(0, sft), (version - 1, ring[version - 1])]
    if previous is not None:
        pairs.append((previous["version"], previous["model"]))
    aggregates, families = [], []
    for start, before in pairs:
        a, f = analyze_transition(
            precision, before, state["model"], start, version, names, out, spectra
        )
        aggregates.append(a)
        families.extend(f)
        print(
            run,
            start,
            version,
            "master norm",
            a["delta"],
            "native norm",
            a["native_delta"],
            flush=True,
        )
    pd.DataFrame(aggregates).to_csv(out / "transitions.csv", index=False)
    pd.DataFrame(families).to_csv(out / "families.csv", index=False)
    np.savez_compressed(out / "spectra.npz", **spectra)


if __name__ == "__main__":
    main()
