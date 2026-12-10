"""Fingerprint the materialized checkpoints, metrics and deployed source used in the report."""

import csv
import gzip
import hashlib
import json
import struct

import yaml
from fetch import CACHE, ROOT, PREFIX, REV

OUT = ROOT / "results/forensics"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rows = []
    for p in sorted(CACHE.glob("*m_*/*/model.safetensors")):
        name, stage = p.parent.parent.name, p.parent.name
        if stage == "pt":
            if name.endswith("bf16"):
                source = f"https://huggingface.co/pavelslab-nyu/Chess-Pretrain-Models/resolve/{REV}/model_{name.rsplit('_', 1)[0]}/model.safetensors"
            else:
                branches = list(
                    csv.DictReader(
                        (ROOT / "results/pavel_repro/nvfp4_budgets.csv").read_text().splitlines()
                    )
                )
                (source,) = [
                    PREFIX + "/20261208/" + r["archive"]
                    for r in branches
                    if name == r["size"] + "_" + r["label"] + "_nvfp4" and r["schedule"] == "linear"
                ]
        elif stage == "sft":
            source = PREFIX + "/20261208/sft/" + name + "/sft_final.tar"
        else:
            source = "local CPU experiment"
        with p.open("rb") as f:
            meta = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            assert p.stat().st_size == f.tell() + max(
                v["data_offsets"][1] for k, v in meta.items() if k != "__metadata__"
            )
        dtypes = sorted({v["dtype"] for k, v in meta.items() if k != "__metadata__"})
        rows.append(
            dict(
                name=name,
                stage=stage,
                source=source,
                tensors=sum(k != "__metadata__" for k in meta),
                contents="projection weights only" if stage == "probe" else "model parameters",
                bytes=p.stat().st_size,
                dtypes=",".join(dtypes),
                sha256=sha(p),
            )
        )
    with (OUT / "checkpoint_inventory.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    sources = [
        CACHE / "code.tar.gz",
        CACHE / "code_v2.tar.gz",
        CACHE / "data.tgz",
        CACHE / "gcs_objects.txt",
        CACHE / "wandb/runs.json",
    ]
    sources += list((ROOT / "results/stage1_sync_rl").glob("*/*"))
    sources += list((CACHE / "stage1").glob("*/*"))
    sources += list((CACHE / "stage2").glob("*/*"))
    sources += list((ROOT / "results").glob("summary_*.json"))
    sources += [ROOT / "results/sft_manifest_18.json", ROOT / "results/pavel_bf16_val_loss_27.json"]
    (OUT / "source_sha256.json").write_text(
        json.dumps({str(p): sha(p) for p in sources if p.is_file()}, indent=2) + "\n"
    )
    runs = json.loads((CACHE / "wandb/runs.json").read_text())
    inventory = [{k: r[k] for k in ("id", "name", "group", "files", "artifacts")} for r in runs]
    (OUT / "wandb_artifacts.json").write_text(json.dumps(inventory, indent=2) + "\n")
    table_files = list((CACHE / "wandb").rglob("sft_and_rl_summary.table.json"))
    if table_files:
        (OUT / "wandb_sft_table.json").write_bytes(table_files[0].read_bytes())
    if (CACHE / "stage1_versions.txt").exists():
        (OUT / "stage1_versions.txt").write_bytes((CACHE / "stage1_versions.txt").read_bytes())
    configs = []
    for directory in sorted((ROOT / "results/stage1_sync_rl").iterdir()):
        path = directory / "config.yaml"
        if not path.is_file():
            path = CACHE / "stage1" / directory.name / "config.yaml"
        if not path.is_file():
            continue
        config = yaml.safe_load(path.read_text())
        actor = config["actor_rollout_ref"]["actor"]
        rollout = config["actor_rollout_ref"]["rollout"]
        configs.append(
            dict(
                name=directory.name,
                precision=config["actor_rollout_ref"]["model"]["forward_precision"],
                lr=actor["optim"]["lr"],
                weight_decay=actor["optim"]["weight_decay"],
                microbatch=actor["ppo_micro_batch_size_per_gpu"],
                loss_reduction=actor["loss_agg_mode"],
                ref_penalty=actor["kl_loss_type"],
                kl_coef=actor["kl_loss_coef"],
                clip_ratio=actor["clip_ratio"],
                rollouts=rollout["n"],
                lag=rollout["policy_lag"],
                compile=rollout["compile_decode"],
                static_cache=rollout["use_static_cache"],
            )
        )
    if configs:
        with (OUT / "stage1_configs.csv").open("w") as out:
            writer = csv.DictWriter(out, fieldnames=configs[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(configs)
    with gzip.GzipFile(filename=OUT / "wandb_history.jsonl.gz", mode="wb", mtime=0) as out:
        for r in runs:
            for line in (CACHE / "wandb" / r["id"] / "history.jsonl").read_text().splitlines():
                out.write(
                    (
                        json.dumps(
                            {"id": r["id"], "history": json.loads(line)}, separators=(",", ":")
                        )
                        + "\n"
                    ).encode()
                )


if __name__ == "__main__":
    main()
