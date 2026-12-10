"""Replay the observed CPU update on its real SFT grid with scales held fixed."""

import argparse

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from fetch import ROOT, CACHE
from weights import representation, ss, LEVELS

OUT = ROOT / "results/forensics"


def fixed_codes(y, scale, outer):
    z = (y.reshape(-1, 16) / outer) / scale.clamp_min(1e-30)
    mag = z.abs()
    c = (
        (mag > 0.25).byte()
        + (mag >= 0.75)
        + (mag > 1.25)
        + (mag >= 1.75)
        + (mag > 2.5)
        + (mag >= 3.5)
        + (mag > 5)
    ).long()
    return c * z.sign().long()


def decode(c, s, o):
    return ((LEVELS[c.abs()] * c.sign() * s) * o).bfloat16().float()


def run(name, transition):
    before = load_file(CACHE / name / "sft/model.safetensors")
    after = load_file(CACHE / name / transition / "model.safetensors")
    totals = {}
    for k in before:
        if not k.endswith("_proj.weight"):
            continue
        x, y = before[k], after[k]
        a, c, s, o, _ = representation(x)
        a = a.reshape(-1, 16)
        step = (y - x).reshape(-1, 16)
        for multiple in [0.1, 1.0, 10.0]:
            target = x + (y - x) * multiple if multiple != 1.0 else y
            b, d, t, u, _ = representation(target)
            frozen = fixed_codes(target, s, o)
            for mode, q, code in [
                ("live", b.reshape_as(a), d),
                ("fixed_scale", decode(frozen, s, o), frozen),
                ("fixed_codes", decode(c, t, u), c),
            ]:
                delta = q - a
                values = np.array(
                    [
                        x.numel(),
                        (code != c).sum().item(),
                        (delta != 0).sum().item(),
                        ss(delta),
                        ss(step * multiple),
                        ((step.double() * multiple) * delta).sum().item(),
                        ss(delta * (s != t)),
                        ss(delta * (d != c)),
                    ]
                )
                key = (multiple, mode)
                totals[key] = totals.get(key, 0) + values
    rows = []
    for (lr, mode), (n, flip, change, q2, d2, dot, sc, cc) in totals.items():
        rows.append(
            dict(
                name=name,
                transition=transition,
                multiplier=lr,
                mode=mode,
                flips=flip / n,
                changes=change / n,
                amplification=np.sqrt(q2 / d2) if d2 else 0,
                cos=dot / np.sqrt(d2 * q2) if d2 * q2 else 0,
                e4_changed_block_energy=sc / q2 if q2 else 0,
                code_changed_energy=cc / q2 if q2 else 0,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / f"scale_{name}_{transition}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--transition", default="probe")
    args = ap.parse_args()
    torch.set_num_threads(1)
    for name in args.names:
        run(name, args.transition)
