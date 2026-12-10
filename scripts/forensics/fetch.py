"""Read-only GCS snapshot, the manifest's SFTs, and their pinned pretraining parents."""

import argparse
import concurrent.futures as cf
import csv
import json
import shutil
import struct
import subprocess
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path("/tmp/forensics_ckpts")
PREFIX = "gs://memorylayers/neon-chess-h100-50m"
GC = ["/snap/bin/gcloud", "--account=tpu-runner@memory-layers.iam.gserviceaccount.com", "storage"]
REV = "febdb56dda84459f7d0056581b22ace1f03df7d6"
PRIMARY = ("10m_9.2B", "20m_11B", "50m_9.2B")


def complete_tensor(path):
    with path.open("rb") as source:
        header = json.loads(source.read(struct.unpack("<Q", source.read(8))[0]))
        end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        return path.stat().st_size == source.tell() + end


def fetch(item):
    uri, dest = item
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or (dest.suffix == ".safetensors" and not complete_tensor(dest)):
        tmp = dest.with_suffix(dest.suffix + ".part")
        if uri.startswith("gs://"):
            subprocess.run(
                [*GC, "cp", "--quiet", uri, str(tmp)], check=True, stdout=subprocess.DEVNULL
            )
        else:
            for query in ("", "?download=true", "?download=1"):
                with (
                    urllib.request.urlopen(uri + query, timeout=120) as source,
                    tmp.open("wb") as out,
                ):
                    shutil.copyfileobj(source, out)
                if dest.suffix != ".safetensors" or complete_tensor(tmp):
                    break
            else:
                raise IOError(f"Incomplete tensor from {uri}")
        tmp.replace(dest)
    if dest.suffix != ".tar":
        return
    with tarfile.open(dest) as archive:
        members = [m for m in archive if m.isfile()]
        models = [m for m in members if Path(m.name).name == "model.safetensors"]
        if len(models) != 1:
            # SFT and anneal exports can include multiple epochs. Prefer the terminal export.
            chosen = [m for m in models if Path(m.name).parent.name == "final"]
            assert len(chosen) == 1, (dest, [m.name for m in models])
            models = chosen
        parent = Path(models[0].name).parent
        for m in members:
            p = Path(m.name)
            if p.parent == parent and (
                p.suffix == ".json" or p.name in ("model.safetensors", "tokenizer.py")
            ):
                with (dest.parent / p.name).open("wb") as out:
                    shutil.copyfileobj(archive.extractfile(m), out)


def main(all_sft=False, stage2_only=False):
    CACHE.mkdir(exist_ok=True)
    listing = subprocess.check_output([*GC, "ls", PREFIX + "/**"], text=True)
    (CACHE / "gcs_objects.txt").write_text(listing)
    objects = listing.splitlines()
    completed = {
        s.rsplit("/", 1)[0]
        for s in objects
        if "/stage2-async-lag/" in s and s.endswith("/complete.json")
    }
    jobs = [
        (s, CACHE / "stage2" / s.split("/")[-2] / s.split("/")[-1])
        for s in objects
        if s.rsplit("/", 1)[0] in completed
    ]
    if not stage2_only:
        versions = subprocess.check_output(
            [*GC, "ls", "--all-versions", PREFIX + "/20261209/stage1-sync-rl/**"], text=True
        )
        (CACHE / "stage1_versions.txt").write_text(versions)
        for uri in objects:
            if "/stage1-sync-rl/" in uri and uri.endswith(("/train.log", "/config.yaml")):
                name, filename = uri.split("/")[-2:]
                local = ROOT / "results/stage1_sync_rl" / name / filename
                if not local.exists():
                    jobs.append((uri, CACHE / "stage1" / name / filename))
        jobs.append(
            (
                PREFIX
                + "/20261204/grpo-long-480-pavel62k/input/stage2-long-6532415-helper-pavel62k-v2.tgz",
                CACHE / "data.tgz",
            )
        )
        for path in ("stage1-sync-rl/code.tar.gz", "stage2-async-lag/code_v2.tar.gz"):
            jobs.append((PREFIX + "/20261209/" + path, CACHE / Path(path).name))
        for r in json.loads((ROOT / "results/sft_manifest_18.json").read_text())["checkpoints"]:
            name = r["name"]
            base = name.rsplit("_", 1)[0]
            if base not in PRIMARY and not all_sft:
                continue
            jobs.append((r["gcs_uri"], CACHE / name / "sft" / "sft_final.tar"))
            if r["precision"] == "bf16":
                for f in ("config.json", "model.safetensors"):
                    jobs.append(
                        (
                            f"https://huggingface.co/pavelslab-nyu/Chess-Pretrain-Models/resolve/{REV}/model_{base}/{f}",
                            CACHE / name / "pt" / f,
                        )
                    )
            else:
                rows = csv.DictReader(
                    (ROOT / "results/pavel_repro/nvfp4_budgets.csv").read_text().splitlines()
                )
                (obj,) = [
                    x["archive"]
                    for x in rows
                    if x["size"] + "_" + x["label"] == base and x["schedule"] == "linear"
                ]
                jobs.append((PREFIX + "/20261208/" + obj, CACHE / name / "pt" / "annealed.tar"))
    errors = []
    with cf.ThreadPoolExecutor(4) as pool:
        pending = {pool.submit(fetch, job): job for job in jobs}
        for future in cf.as_completed(pending):
            try:
                future.result()
            except Exception as e:
                errors.append((pending[future][0], str(e)))
    if errors:
        raise RuntimeError(errors)
    if not stage2_only:
        for filename, subdir in [("code.tar.gz", "s1"), ("code_v2.tar.gz", "s2"), ("data.tgz", "")]:
            with tarfile.open(CACHE / filename) as tar:
                for member in tar:
                    path = Path(member.name)
                    if not member.isfile() or path.is_absolute() or ".." in path.parts:
                        continue
                    if filename == "data.tgz" and (
                        path.parts[0] != "data" or path.suffix != ".parquet"
                    ):
                        continue
                    dest = CACHE / subdir / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("wb") as out:
                        shutil.copyfileobj(tar.extractfile(member), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-sft", action="store_true")
    parser.add_argument("--stage2-only", action="store_true")
    args = parser.parse_args()
    main(args.all_sft, args.stage2_only)
