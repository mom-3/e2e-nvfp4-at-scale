"""Summarize small metadata members from the archived uncompressed chess checkpoint tars.

Optional rebuild: supply the mirrored 20261208/{wsd-pretrain,wsd-anneal,sft} tree,
or flattened metadata directories (one directory per run, slash replaced by underscore).
The compact checked-in tables suffice for every offline figure.
"""

import argparse
import json
import re
import tarfile
from pathlib import Path

from extract import RESULTS, OUT, read, write_csv

BATCH = 524288
WSD = {"5m": "5m-nvfp4", "10m": "10m-nvfp4", "20m": "20m-nvfp4-4x", "50m": "50m-nvfp4-4x"}


ARCH_FIELDS = (
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
)


def architecture(cfg):
    assert not cfg.get("attention_bias", False)
    return {k: cfg[k] for k in ARCH_FIELDS}


def member(root, label, obj, suffix):
    if (root / label).is_dir():
        files = list((root / label).glob("*" + suffix.replace("/", "_")))
        if suffix == "config.yaml":
            files.sort(key=lambda p: -len(p.name))
        return files[0].read_bytes()
    with tarfile.open(root / obj, "r:") as tar:
        matches = [m for m in tar if m.isfile() and m.name.endswith(suffix)]
        return tar.extractfile(matches[0]).read()


def history(raw):
    # A few archived JSONL records contain NUL padding. Only complete JSON objects qualify.
    by_step = {}
    previous = -1
    for line in raw.splitlines():
        try:
            r = json.loads(line.lstrip(b"\x00"))
        except ValueError:
            continue
        if r["step"] < previous:
            by_step = {k: v for k, v in by_step.items() if k < r["step"]}
        previous = r["step"]
        if r["type"] == "eval":
            by_step[r["step"]] = r["loss"]
    return dict(sorted(by_step.items()))


def main(root):
    curves, evidence, configs = [], [], []
    step_counts = {}
    mainlines = []
    for size, label in [*WSD.items(), ("10m", "10m-bf16-check")]:
        obj = f"wsd-pretrain/neon-wsd-{label}/final.tar"
        terminal = json.loads(member(root, label, obj, "latest/training_state.json"))["step"]
        points = history(member(root, label, obj, "metrics.jsonl"))
        assert max(points) == terminal
        step_counts[label] = terminal
        cfg = member(root, label, obj, "config.yaml").decode()
        mainlines.append(
            dict(
                branch=label,
                terminal_step=terminal,
                global_tokens_per_step=BATCH,
                eval_shards=" ".join(re.findall(r"raw\.\d+\.npy", cfg)),
                archive=obj,
            )
        )
        for s, loss in points.items():
            curves.append(
                dict(
                    archive=obj,
                    size=size,
                    branch=label,
                    stage="mainline",
                    step=s,
                    tokens=s * BATCH,
                    loss=loss,
                )
            )
    for path in sorted(RESULTS.glob("summary_*.json")):
        for r in read(path):
            size, ckpt = r["size"], r["ckpt"]
            base = step_counts[WSD[size]] if ckpt in ("final", "latest") else int(ckpt.split("_")[1])
            branch = f"{size}_{r['tokens']}_{'latest' if ckpt == 'final' else ckpt}"
            if r.get("sched") == "1-sqrt":
                branch += "_1sqrt"
            obj = f"wsd-anneal/{size}/{branch}/annealed.tar"
            points = history(member(root, "anneal_" + branch, obj, "metrics.jsonl"))
            cfg = json.loads(member(root, "anneal_" + branch, obj, "final/config.json"))
            end = max(points)
            assert end == r["anneal_steps"] and abs(points[end] - r["val_loss"]) < 0.00005
            evidence.append(
                dict(
                    size=size,
                    label=r["tokens"],
                    schedule=r.get("sched", "linear"),
                    **architecture(cfg),
                    tied=cfg["tie_word_embeddings"],
                    vocab=cfg["vocab_size"],
                    base_steps=base,
                    anneal_steps=end,
                    total_tokens=(base + end) * BATCH,
                    loss=points[end],
                    archive=obj,
                )
            )
            for s, loss in points.items():
                curves.append(
                    dict(
                        archive=obj,
                        size=size,
                        branch=branch,
                        stage="anneal",
                        step=s,
                        tokens=(base + s) * BATCH,
                        loss=loss,
                    )
                )
    for r in read(RESULTS / "sft_manifest_18.json")["checkpoints"]:
        name = r["name"]
        obj = f"sft/{name}/sft_final.tar"
        cfg = json.loads(member(root, name, obj, "final/config.json"))
        state = json.loads(member(root, name, obj, "final/training_state.json"))
        configs.append(
            dict(
                name=name,
                step=state["step"],
                epoch=state["epoch"],
                **architecture(cfg),
                vocab=cfg["vocab_size"],
                tied=cfg["tie_word_embeddings"],
                rope_theta=cfg.get("rope_theta"),
                rope_parameters=json.dumps(cfg.get("rope_parameters")),
                rope_scaling=json.dumps(cfg.get("rope_scaling")),
                archive=obj,
            )
        )
    write_csv(OUT / "mainline_receipts.csv", mainlines)
    write_csv(OUT / "nvfp4_budgets.csv", evidence)
    write_csv(OUT / "pretrain_history.csv", curves)
    write_csv(OUT / "sft_configs.csv", configs)


def cards(root):
    """Parse the pinned model_*/README.md and config.json files from Chess-Pretrain-Models."""
    rows = []
    for r in read(RESULTS / "pavel_bf16_val_loss_27.json"):
        directory = root / r["ckpt"]
        card = (directory / "README.md").read_text()
        cfg = read(directory / "config.json")
        tok = int(re.search(r"pretraining tokens.*?\(([\d,]+)\)", card)[1].replace(",", ""))
        row = dict(checkpoint=r["ckpt"], size=r["size"], tokens=tok, tied=cfg["tie_word_embeddings"])
        for k in (
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
        ):
            row[k] = cfg[k]
        assert "test_B0" in card
        for k in (1, 4, 8, 16):
            result = re.search(rf"pass@{k}\s*\|\s*([.\d]+)%", card)
            row[f"B0_pass{k}_pct"] = float(result[1]) if result else ""
        rows.append(row)
    write_csv(OUT / "bf16_model_cards.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archives", type=Path)
    ap.add_argument("--cards", type=Path, help="pinned public model-card snapshot directory")
    args = ap.parse_args()
    main(args.archives)
    if args.cards:
        cards(args.cards)
