"""Whole-learner expected-score VJPs on the public, paired 85-way rollout replay.

Run after score_centering_probe.py has collected this precision's logits. Each
position has equal weight. T and S are two zero-sum vocabulary contrasts at the
same learner and all parameter gradients flow through its native training STE.
The alternate path interchanges when the layout change is measured. The symmetric
path averages the contrasts before the backward pass. --export-dir writes the
unflattened gradients keyed by parameter name, with the signs of the expected
log-probability scores. --per-prefix includes an independent 85-class readout
Jacobian check and the full parameter null test for q=p.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/forensics/score_centering"
CACHE = Path("/tmp/forensics_ckpts")


def layer_group(name):
    if name in {"model.embed_tokens.weight", "lm_head.weight"}:
        return "embedding_or_head"
    if name.endswith("_proj.weight"):
        return "projections"
    return "other"


def calculate_geometry(names, gradients, combined=None):
    """Float64 accumulation over unflattened parameter groups."""
    slices = {"all": np.zeros(5)}
    for i, (name, t, s) in enumerate(zip(names, *gradients, strict=True)):
        tv, sv = t.to(torch.float64).flatten(), s.to(torch.float64).flatten()
        vals = [tv.dot(tv).item(), sv.dot(sv).item(), tv.dot(sv).item(), 0.0, 0.0]
        if combined is not None:
            total = combined[i].to(torch.float64).flatten()
            error = total - tv - sv
            vals[3:] = [error.dot(error).item(), total.dot(total).item()]
        key = layer_group(name)
        slices.setdefault(key, np.zeros(5))
        slices[key] += vals
        slices["all"] += vals
    result = []
    for key, (tt, ss, ts, ee, cc) in slices.items():
        t, s = np.sqrt([tt, ss])
        net = np.sqrt(max(0.0, tt + ss + 2 * ts))
        result.append(
            {
                "parameters": key,
                "tim_norm": t,
                "stale_norm": s,
                "cosine": ts / (t * s),
                "stale_over_tim": s / t,
                "resultant_norm": net,
                "resultant_over_path": net / (t + s),
                "superposition_rel_error": np.sqrt(ee / cc) if cc else None,
            }
        )
    return result


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def adam_primary(precision, cache, out, export_dir):
    """Apply the saved bias-corrected AdamW denominator to each score separately."""
    from score_centering_probe import STEPS, sha

    old, current = STEPS[precision]
    actor = cache / f"stage2_learners/50m_{precision}_lag2/global_step_{current}/actor"
    assert (
        sha(actor / "learner.pt")
        == json.loads((actor / "learner.receipt.json").read_text())["sha256"]
    )
    checkpoint = torch.load(
        actor / "learner.pt", mmap=True, map_location="cpu", weights_only=True
    )
    optimizer = checkpoint["optimizer"]
    [group] = optimizer["param_groups"]
    beta2, eps = group["betas"][1], group["eps"]
    scores = torch.load(
        export_dir / f"{precision}_layout_at_old_score_vectors.pt",
        mmap=True,
        map_location="cpu",
        weights_only=True,
    )
    a, b = [], []
    # The worker passes model.parameters() to one AdamW group. The gradient
    # export uses the same named_parameters() traversal and removes tied duplicates.
    assert len(scores["tim"]) == len(scores["stale"]) == len(group["params"])
    for key, index in zip(scores["tim"], group["params"], strict=True):
        state = optimizer["state"][index]
        v = state["exp_avg_sq"].double()
        assert v.shape == scores["tim"][key].shape == checkpoint["model"][key].shape
        k = int(state["step"])
        assert k == current
        d = (v / (1 - beta2**k)).sqrt() + eps
        a.append(scores["tim"][key].double() / d)
        b.append(scores["stale"][key].double() / d)
    rows = [
        {
            "precision": precision,
            "old_version": old,
            "learner_version": current,
            "metric": "cosine_after_frozen_AdamW_diagonal",
            "beta2": beta2,
            "eps": eps,
            **row,
        }
        for row in calculate_geometry(list(scores["tim"]), (a, b))
    ]
    write_rows(out / f"{precision}_adam_diagonal.csv", rows)
    return rows


def head_control(logits, hidden, contrasts):
    """Enumerate 85 FP64 action-score derivatives of the local readout at one prefix."""
    z, h = logits.detach().double(), hidden.detach().double()

    # The constant anchors this linear readout at the archived, rounded logits.
    def perturbed_logp(dw):
        return (z + dw @ h).log_softmax(-1)

    weight_change = h.new_zeros(z.numel(), h.numel())
    action_scores = torch.autograd.functional.jacobian(
        perturbed_logp, weight_change, vectorize=True
    ).reshape(z.numel(), -1)
    results = {}
    for key, delta in contrasts.items():
        enumerated = delta @ action_scores
        direct = torch.outer(delta, h).flatten()
        results[key] = ((enumerated - direct).norm() / direct.norm()).item()
    results["on_policy_mean_head_score_norm"] = (
        (z.softmax(-1) @ action_scores).norm().item()
    )
    return results


def measure(
    precision, cache, out, threads, by_source=False, per_prefix=False, export_dir=None
):
    from score_centering_probe import model_at

    torch.set_num_threads(threads)
    with np.load(out / f"{precision}_rollout.npz", allow_pickle=False) as data:
        ids, mask, pos = [
            torch.from_numpy(data[k].copy()).long() for k in ("ids", "mask", "pos")
        ]
        logits = {
            key: torch.from_numpy(data[key].copy()).double()
            for key in ("old_cached", "old_full", "new_cached", "new_full")
        }
    samples, positions, vocab = logits["new_full"].shape
    length = ids.shape[1]
    assert (samples, positions, vocab) == (8, 32, 85)
    step = {"nvfp4": 400, "bf16": 600}[precision]
    model = model_at(precision, step, cache)
    model.eval()
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    hidden = []
    if per_prefix:
        hook = model.get_output_embeddings().register_forward_pre_hook(
            lambda _module, args: hidden.append(args[0].detach())
        )
    new_full = model(
        input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False
    ).logits[:, length - positions :]
    probs = {k: z.softmax(-1) for k, z in logits.items()}
    replay_error = (
        (new_full.detach().double().softmax(-1) - probs["new_full"]).abs().max().item()
    )
    assert replay_error < 1.0e-8, (
        f"Autograd did not replay recorded learner probabilities: {replay_error}"
    )

    # Zero sum at every position means a VJP through logits equals the VJP
    # through log-softmax. Cast the FP64 probability contrast only at the VJP.
    def vjp(delta, label, normalizer=samples * positions):
        assert delta.sum(-1).abs().max() < 1.0e-13
        print(f"{precision}: {label} VJP", flush=True)
        return torch.autograd.grad(
            outputs=new_full,
            inputs=tuple(params.values()),
            grad_outputs=(delta / normalizer).to(new_full),
            retain_graph=True,
        )

    tim = probs["old_cached"] - probs["old_full"]
    stale = probs["old_full"] - probs["new_full"]
    if per_prefix:
        hook.remove()
        head = head_control(
            new_full[0, 15],
            hidden[0][0, length - positions + 15],
            {"tim_relative_error": tim[0, 15], "stale_relative_error": stale[0, 15]},
        )
        # At identical behavior and learner probabilities the mean conditional score
        # must vanish. Differentiate the frozen-probability CE, avoiding a trivial
        # pre-subtracted zero seed as a check on normalization and autograd.
        logp = new_full.double().log_softmax(-1)
        negative_ce = (logp.detach().exp() * logp).sum(-1).mean()
        zero = torch.autograd.grad(
            negative_ce, tuple(params.values()), retain_graph=True
        )
        null_norm = np.sqrt(sum(g.double().square().sum().item() for g in zero))
        del zero
        assert null_norm < 1e-11
        (out / f"{precision}_vjp_null_checks.json").write_text(
            json.dumps(
                {"direct_85_readout": head, "whole_learner_zero_score_norm": null_norm},
                indent=2,
            )
            + "\n"
        )
        rows = []
        offset = 15
        for i in range(samples):
            weights = torch.zeros(samples, positions, 1, dtype=tim.dtype)
            weights[i, offset] = 1.0
            a = vjp(weights * tim, f"trajectory {i} TIM", normalizer=1)
            b = vjp(weights * stale, f"trajectory {i} stale", normalizer=1)
            for row in calculate_geometry(list(params), (a, b)):
                rows.append(
                    {
                        "precision": precision,
                        "old_version": step - 50,
                        "learner_version": step,
                        "path": "layout_at_old",
                        "trajectory": i,
                        "prefix_source": "nvfp4" if i < 4 else "bf16",
                        "puzzle": ("4DB99", "1ATtY", "4EavW", "3yLvf")[i % 4],
                        "fixture_position_offset": offset,
                        "zero_mean_score_null_norm": null_norm,
                        **row,
                    }
                )
            del a, b
            write_rows(out / f"{precision}_individual_prefix_vjp.csv", rows)
        return rows
    if by_source:
        # Mask rows in the original forward graph so the scorer layout stays identical.
        rows = []
        for source, first in [("nvfp4", 0), ("bf16", 4)]:
            weights = torch.zeros(samples, 1, 1, dtype=tim.dtype)
            weights[first : first + 4] = 2.0
            a = vjp(weights * tim, source + " source TIM")
            b = vjp(weights * stale, source + " source stale")
            for row in calculate_geometry(list(params), (a, b)):
                rows.append(
                    {
                        "precision": precision,
                        "old_version": step - 50,
                        "learner_version": step,
                        "path": "layout_at_old",
                        "prefix_source": source,
                        "prefix_positions": 4 * positions,
                        **row,
                    }
                )
            del a, b
            write_rows(out / f"{precision}_parameter_by_source.csv", rows)
        return rows
    newer_tim = probs["new_cached"] - probs["new_full"]
    cached_age = probs["old_cached"] - probs["new_cached"]
    total = vjp(probs["old_cached"] - probs["new_full"], "total")
    rows = []
    for label, delta1, delta2 in [
        ("layout_at_old", tim, stale),
        ("layout_at_new", newer_tim, cached_age),
        ("symmetric", (tim + newer_tim) * 0.5, (stale + cached_age) * 0.5),
    ]:
        a = vjp(delta1, label + " TIM")
        b = vjp(delta2, label + " stale")
        if export_dir is not None:
            export_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "tim": dict(zip(params, a, strict=True)),
                    "stale": dict(zip(params, b, strict=True)),
                },
                export_dir / f"{precision}_{label}_score_vectors.pt",
            )
        for row in calculate_geometry(list(params), (a, b), total):
            rows.append(
                {
                    "precision": precision,
                    "old_version": step - 50,
                    "learner_version": step,
                    "path": label,
                    "prefix_positions": samples * positions,
                    **row,
                }
            )
        del a, b
    write_rows(out / f"{precision}_parameter_geometry.csv", rows)
    meta = {
        "precision": precision,
        "threads": threads,
        "num_parameters": sum(v.numel() for v in params.values()),
        "num_tensors": len(params),
        "max_recomputed_probability_abs_error": replay_error,
        "torch_version": str(torch.__version__),
        "tied_embeddings": model.get_input_embeddings().weight
        is model.get_output_embeddings().weight,
        "max_primary_contrast_row_sum_abs": max(
            z.sum(-1).abs().max().item() for z in (tim, stale)
        ),
        "coefficient_normalization": "uniform mean over all 8 x 32 states",
    }
    (out / f"{precision}_parameter_checks.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=["bf16", "nvfp4"])
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--export-dir",
        type=Path,
        help="optionally save both whole parameter vectors for each pooled decomposition as .pt",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--adam-primary",
        action="store_true",
        help="apply the saved AdamW diagonal to primary gradients from --export-dir",
    )
    scope.add_argument(
        "--by-source",
        action="store_true",
        help="split trajectories by archive of origin while holding the batched scorer fixed",
    )
    scope.add_argument(
        "--per-prefix",
        action="store_true",
        help="one conditional vocabulary score at the predetermined offset 15 in each trajectory",
    )
    args = parser.parse_args()
    if args.adam_primary:
        if args.export_dir is None:
            parser.error(
                "--adam-primary requires --export-dir containing the primary vectors"
            )
        torch.set_num_threads(args.threads)
        print(
            adam_primary(args.precision, args.cache, args.out, args.export_dir),
            flush=True,
        )
        return
    print(
        measure(
            args.precision,
            args.cache,
            args.out,
            args.threads,
            args.by_source,
            args.per_prefix,
            args.export_dir,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
