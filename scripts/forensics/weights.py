"""Exact layer spectra, block statistics and update accounting; CPU ATen forward oracle."""

import argparse
import json
import sys

import numpy as np
import pandas as pd
import scipy.linalg
import torch
from safetensors.torch import load_file

from fetch import ROOT, CACHE

sys.path.insert(0, str(CACHE / "s1") if (CACHE / "s1").is_dir() else str(ROOT))
from llm_tokens.chess.projection_precision import e4mx, quantize_eager

OUT = ROOT / "results/forensics"
LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
GAPS = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 2.0])


def representation(x):
    b = x.reshape(-1, 16)
    outer = (b.abs().max() / 2688).clamp_min(torch.finfo(x.dtype).tiny)
    target = b / outer
    scale = e4mx(target.abs().amax(1, keepdim=True) / 6, 3)
    z = target / torch.where(scale == 0, 1.0, scale)
    a = z.abs()
    code = (
        (a > 0.25).byte()
        + (a >= 0.75)
        + (a > 1.25)
        + (a >= 1.75)
        + (a > 2.5)
        + (a >= 3.5)
        + (a > 5)
    ).long()
    signed = code * z.sign().long()
    decoded = ((LEVELS[code] * z.sign() * scale) * outer).bfloat16().float().reshape_as(x)
    assert torch.equal(decoded, quantize_eager(x, "nvfp4", weight=True).float())
    gap = (GAPS[code] * scale * outer).reshape_as(x)
    return decoded, signed, scale, outer.item(), gap


def ss(x):
    return torch.linalg.vector_norm(x, dtype=torch.float64).item() ** 2


def spectrum(mat):
    sv = scipy.linalg.svdvals(mat.contiguous().numpy(), check_finite=False)
    sv = sv.astype(np.float64)
    energy = sv**2
    if sv[0] == 0:
        return sv, dict(stable=0, effective=0, tail_energy=0)
    p = sv[sv > 0] / sv.sum()
    return sv, dict(
        stable=energy.sum() / energy[0],
        effective=np.exp(-(p * np.log(p)).sum()),
        tail_energy=energy[len(sv) // 2 :].sum() / energy.sum(),
    )


def desc(x, q, codes, scale, outer):
    sd = x.std(unbiased=False)
    pct = np.percentile(scale.numpy(), [1, 50, 99])
    return dict(
        w2=ss(x),
        err2=ss(x - q),
        snr=np.sqrt(ss(x) / ss(x - q)),
        zero=(codes == 0).float().mean().item(),
        max_code=(codes.abs() == 7).float().mean().item(),
        scale_zero=(scale == 0).float().mean().item(),
        scale_max=(scale == 448).float().mean().item(),
        outer=outer,
        max_abs=x.abs().max().item(),
        max_sigma=(x.abs().max() / sd).item(),
        kurtosis=(((x - x.mean()) / sd) ** 4).mean().item(),
        scale_p01=pct[0],
        scale_p50=pct[1],
        scale_p99=pct[2],
    )


def analyze(name, before, after, transition, spectra, states):
    rows = []
    for k in before:
        if not k.endswith("_proj.weight"):
            continue
        x, y = before[k].float(), after[k].float()
        assert x.shape == y.shape
        a, c, s, o, gap = representation(x)
        b, d, t, u, _ = representation(y)
        delta, dq = y - x, b - a
        op = y.bfloat16().float() - x.bfloat16().float() if name.endswith("bf16") else dq
        row = dict(
            name=name,
            transition=transition,
            layer=k,
            projection=k.split(".")[-2],
            n=x.numel(),
            dim=min(x.shape),
            m=x.shape[0],
            k=x.shape[1],
            d2=ss(delta),
            qd2=ss(dq),
            actual2=ss(op),
            dot=(delta.double() * dq).sum().item(),
            actual_dot=(delta.double() * op).sum().item(),
            flip=(c != d).float().mean().item(),
            value_change=(a != b).float().mean().item(),
            actual_change=(op != 0).float().mean().item(),
            master_change=(delta != 0).float().mean().item(),
            scale_flip=(s != t).float().mean().item(),
            above_gap=(delta.abs() >= gap).float().mean().item(),
            relative_gap_median=(delta.abs() / gap.clamp_min(1e-30)).median().item(),
            samecode_qd2=ss(dq.reshape(-1, 16) * (c == d)),
            gap2=ss(gap),
        )
        for lab, stats in [("before", desc(x, a, c, s, o)), ("after", desc(y, b, d, t, u))]:
            row.update({f"{lab}_{key}": v for key, v in stats.items()})
        for lab, mat in [("before", x), ("after", y), ("delta", delta), ("effective_delta", op)]:
            cachekey = (
                k
                + "/"
                + (
                    states[0]
                    if lab == "before"
                    else states[1]
                    if lab == "after"
                    else transition + "/" + lab
                )
            )
            if cachekey not in spectra:
                vals, metrics = spectrum(mat)
                spectra[cachekey] = vals.astype(np.float32)
            else:
                vals = spectra[cachekey].astype(np.float64)
                p = vals[vals > 0] / vals.sum()
                metrics = dict(
                    stable=sum(vals**2) / vals[0] ** 2,
                    effective=np.exp(-sum(p * np.log(p))),
                    tail_energy=sum(vals[len(vals) // 2 :] ** 2) / sum(vals**2),
                )
            row.update({lab + "_" + metric: v for metric, v in metrics.items()})
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs="*")
    ap.add_argument(
        "--transition", choices=["pt_sft", "probe", "chess_pilot", "historical"], default="pt_sft"
    )
    args = ap.parse_args()
    torch.set_num_threads(1)
    (OUT / "weights").mkdir(exist_ok=True, parents=True)
    for name in args.names or sorted(p.name for p in CACHE.glob("*m_*B_*") if p.is_dir()):
        base = CACHE / name
        trans = args.transition
        before = load_file(base / ("pt" if trans == "pt_sft" else "sft") / "model.safetensors")
        before = {k.removeprefix("_orig_mod."): v for k, v in before.items()}
        if trans == "historical":
            path = base / "rl" / "learner.pt"
            state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            run = json.loads(
                (ROOT / "results/stage1_sync_rl" / name / "full_eval.json").read_text()
            )
            assert (
                state["version"] == run["checkpoint_step"]
                and state["lag"] == 0
                and state["precision"] == run["precision"]
            )
            after = state["model"]
        else:
            after = load_file(base / ("sft" if trans == "pt_sft" else trans) / "model.safetensors")
        spectra = {}
        rows = analyze(name, before, after, trans, spectra, ("start", "end"))
        assert (
            len(rows) == 7 * json.loads((base / "sft/config.json").read_text())["num_hidden_layers"]
        )
        pd.DataFrame(rows).to_csv(OUT / "weights" / f"{name}_{trans}.csv", index=False)
        np.savez_compressed(CACHE / name / f"spectra_{trans}.npz", **spectra)
        print(name, trans, len(rows), flush=True)


if __name__ == "__main__":
    main()
