"""Separate scoring layout and policy age on frozen 50M lag-two learner logits."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
SCORES = ROOT / "results/forensics/stage2_policy"


def distributions(folder, tag):
    pieces = {"cached": [], "full": []}
    for offset in range(0, 16, 4):
        with np.load(folder / f"{tag}_{offset}.npz") as data:
            for layout, parts in pieces.items():
                logs = data[layout].astype(np.float64)
                parts.append(logs - logsumexp(logs, axis=-1, keepdims=True))
    return {path: np.concatenate(parts) for path, parts in pieces.items()}


def measure(precision, activation, start, end, tag):
    def folder(step):
        return SCORES / f"50m_{precision}_lag2_{step}_{activation}"

    old_dir = folder(start if tag == "t" else end)
    new_dir = folder(end)
    assert json.loads((old_dir / "contexts.json").read_text()) == json.loads(
        (new_dir / "contexts.json").read_text()
    )
    old = distributions(old_dir, tag)
    new = distributions(new_dir, "t")
    p, q, r = old["cached"], old["full"], new["full"]
    assert p.shape == q.shape == r.shape and p.shape[:2] == (16, 6)
    layout = (np.exp(p) * (p - q)).sum(axis=-1)
    age = (np.exp(q) * (q - r)).sum(axis=-1)
    cross = ((np.exp(p) - np.exp(q)) * (q - r)).sum(axis=-1)
    total = (np.exp(p) * (p - r)).sum(axis=-1)
    np.testing.assert_allclose(layout + age + cross, total, atol=2e-14, rtol=2e-12)
    return {
        "precision": precision,
        "activation": activation,
        "old_version": start,
        "new_version": end,
        "age_updates": end - start,
        "puzzles": len(total),
        "positions": total.size,
        "layout_kl": layout.mean(),
        "same_layout_age_kl": age.mean(),
        "interaction_term": cross.mean(),
        "combined_kl": total.mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/forensics/stage2_lag"
    )
    args = parser.parse_args()
    rows = [measure("bf16", "bf16", 598, 600, "tminus2")]
    for a in ("nvfp4", "bf16"):
        for start, end, tag in [
            (348, 350, "tminus2"),
            (398, 400, "tminus2"),
            (350, 400, "t"),
        ]:
            rows.append(measure("nvfp4", a, start, end, tag))
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "frozen_kl.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
