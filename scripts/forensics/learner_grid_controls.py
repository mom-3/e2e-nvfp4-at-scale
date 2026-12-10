"""Apply the same saved Adam displacement to both forward grids and test boundary alignment."""

import argparse
import json

import pandas as pd
import torch
from safetensors.torch import load_file

from fetch import CACHE, ROOT
from weights import GAPS, representation, ss

OUT = ROOT / "results/forensics/stage2_grid"
BOUNDS = torch.tensor(
    [
        -torch.inf,
        -5,
        -3.5,
        -2.5,
        -1.75,
        -1.25,
        -0.75,
        -0.25,
        0.25,
        0.75,
        1.25,
        1.75,
        2.5,
        3.5,
        5,
        torch.inf,
    ]
)


def near(weights, codes, scales, outer):
    x = (weights.reshape(-1, 16) / outer) / scales.clamp_min(torch.finfo(weights.dtype).tiny)
    ix = codes.reshape_as(x) + 7
    distance = torch.minimum((x - BOUNDS[ix]).abs(), (BOUNDS[ix + 1] - x).abs())
    widths = GAPS[codes.abs()].reshape_as(x)
    return [(distance <= threshold * widths).sum().item() for threshold in [0, 0.0001, 0.001, 0.01]]


def run(precision, step):
    torch.set_num_threads(1)
    run_name = f"50m_{precision}_lag2"
    ck = CACHE / "stage2_learners" / run_name / f"global_step_{step}/actor/learner.pt"
    ckpt = torch.load(ck, weights_only=True, map_location="cpu", mmap=True)
    assert ckpt["version"] == step and ckpt["lag"] == 2 and ckpt["precision"] == precision
    initial = load_file(CACHE / f"50m_9.2B_{precision}/sft/model.safetensors")
    rows = []
    for key, x in ckpt["snapshots"][step - 1].items():
        if not key.endswith("_proj.weight"):
            continue
        y = ckpt["model"][key]
        delta = y - x
        q0, c0, s0, o0, _ = representation(x)
        xb = x.bfloat16().float()
        _, ci, si, oi, _ = representation(initial[key])
        late_near = near(x, c0, s0, o0)
        start_near = near(initial[key], ci, si, oi)
        for variant in ("actual", "reversed", "shift1", "shift7", "shift11"):
            if variant == "actual":
                candidate = y
            elif variant == "reversed":
                candidate = x - delta
            else:
                offset = int(variant.removeprefix("shift"))
                candidate = x + delta.reshape(-1, 16).roll(offset, 1).reshape_as(x)
            d = candidate - x
            q1, c1, _, _, _ = representation(candidate)
            for grid, change in (("nvfp4", q1 - q0), ("bf16", candidate.bfloat16().float() - xb)):
                row = dict(
                    layer=key,
                    variant=variant,
                    grid=grid,
                    n=x.numel(),
                    master2=ss(d),
                    effective2=ss(change),
                    dot=(change.double() * d).sum().item(),
                    changed=int(change.count_nonzero()),
                    signed_code_flips=int((c0 != c1).sum()) if grid == "nvfp4" else None,
                )
                for phase, counts in [("sft", start_near), ("before_last_update", late_near)]:
                    for t, count in zip(["exact", "1e-4", "1e-3", "1e-2"], counts):
                        row[f"{phase}_within_{t}"] = count
                rows.append(row)
    folder = OUT / f"{run_name}_{step}"
    folder.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "layers.csv", index=False)
    summarize(folder, frame)
    print(run_name, step, flush=True)


def summarize(folder, frame):
    grouped = []
    for (variant, grid), items in frame.groupby(["variant", "grid"]):
        a = items.sum(numeric_only=True)
        denominator = (a.master2 * a.effective2) ** 0.5
        grouped.append(
            dict(
                variant=variant,
                grid=grid,
                changed=a.changed / a.n,
                code_flips=a.signed_code_flips / a.n if grid == "nvfp4" else None,
                amplification=(a.effective2 / a.master2) ** 0.5,
                cosine=a["dot"] / denominator if denominator else None,
                aligned_multiple=a["dot"] / a.master2,
            )
        )
    pd.DataFrame(grouped).to_csv(folder / "contrasts.csv", index=False)
    counts = frame[(frame["variant"] == "actual") & (frame["grid"] == "nvfp4")].sum(
        numeric_only=True
    )
    proportions = {k: v / counts.n for k, v in counts.items() if "_within_" in k}
    (folder / "boundary_fractions.json").write_text(json.dumps(proportions, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=["bf16", "nvfp4"])
    parser.add_argument("step", type=int)
    args = parser.parse_args()
    run(args.precision, args.step)
