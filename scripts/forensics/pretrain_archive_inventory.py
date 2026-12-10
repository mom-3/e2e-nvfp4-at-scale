"""Recover and inventory GCS pretrain/anneal checkpoints and all 18 manifest SFT archives."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch import CACHE, GC, PREFIX, ROOT

OUT = ROOT / "results/forensics"
BASE = CACHE / "pretrain_archives"
REMOTE_ROOT = PREFIX + "/"
OLD = re.compile(r"20261204/(bf16|nvfp4|e4m3)/pretrain(?:-resume)?\.tar$")


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, records):
    target = OUT / name
    with target.open("w") as fp:
        writer = csv.DictWriter(fp, records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def inventory():
    proc = subprocess.run(
        [*GC, "ls", "--long", "--all-versions", PREFIX + "/**"],
        capture_output=True,
        text=True,
        check=True,
    )
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "generation_listing.txt").write_text(proc.stdout)
    known = {}
    for r in rows(ROOT / "results/pavel_repro/nvfp4_budgets.csv"):
        path = CACHE / (r["size"] + "_" + r["label"] + "_nvfp4") / "pt/annealed.tar"
        if path.exists() and r["schedule"] == "linear":
            known["20261208/" + r["archive"]] = path
    for r in json.loads((ROOT / "results/sft_manifest_18.json").read_text())["checkpoints"]:
        known[r["gcs_uri"].removeprefix(REMOTE_ROOT)] = CACHE / r["name"] / "sft/sft_final.tar"
    records = []
    for line in proc.stdout.splitlines():
        match = re.match(r"\s*(\d+)\s+([^ ]+)\s+(gs://\S+)#(\d+)\s+", line)
        if not match:
            continue
        size, uploaded, uri, generation = match.groups()
        obj = uri.removeprefix(REMOTE_ROOT)
        if obj.startswith("20261208/wsd-pretrain/") and obj.endswith(".tar"):
            stage = "wsd"
        elif obj.startswith("20261208/wsd-anneal/") and obj.endswith("/annealed.tar"):
            stage = "anneal"
        elif OLD.match(obj):
            stage = "legacy_pretrain"
        elif obj.startswith("20261208/sft/") and obj.endswith("/sft_final.tar"):
            stage = "sft"
        else:
            continue
        path = known.get(obj, BASE / obj)
        records.append(
            dict(
                stage=stage,
                object=obj,
                generation=generation,
                uploaded=uploaded,
                bytes=int(size),
                archive_path=str(path),
            )
        )
    assert len({r["object"] for r in records}) == len(records), (
        "Versioned duplicates require generation-specific destinations"
    )
    return records


def fetch(row):
    path = Path(row["archive_path"])
    if not path.exists() or path.stat().st_size != row["bytes"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        subprocess.run(
            [*GC, "cp", "--quiet", REMOTE_ROOT + row["object"] + "#" + row["generation"], str(tmp)],
            check=True,
        )
        assert tmp.stat().st_size == row["bytes"]
        tmp.replace(path)
    return row


def inspect(row):
    found = []
    with (
        tarfile.open(row["archive_path"], mode="r:") as tar,
        open(row["archive_path"], "rb") as source,
    ):
        for mem in tar:
            if not mem.isfile() or not mem.name.endswith(
                ("model.safetensors", "pytorch_model.bin")
            ):
                continue
            source.seek(mem.offset_data)
            digest = hashlib.sha256()
            remaining = mem.size
            while remaining:
                data = source.read(min(4 * 1024 * 1024, remaining))
                if not data:
                    raise EOFError(row["archive_path"])
                digest.update(data)
                remaining -= len(data)
            direct = Path(mem.name).parent.name
            found.append(
                dict(
                    stage=row["stage"],
                    object=row["object"],
                    generation=row["generation"],
                    member=mem.name,
                    offset=mem.offset_data,
                    bytes=mem.size,
                    sha256=digest.hexdigest(),
                    directory=direct,
                )
            )
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    if args.inspect_only:
        archives = rows(OUT / "pretrain_archives.csv")
    else:
        archives = inventory()
        write("pretrain_archives.csv", archives)
        with ThreadPoolExecutor(4) as pool:
            for row in pool.map(fetch, archives):
                print("materialized", row["object"], flush=True)
    if not args.inventory_only:
        with ThreadPoolExecutor(3) as pool:
            members = [m for batch in pool.map(inspect, archives) for m in batch]
        write("pretrain_archive_members.csv", members)
        print(
            "archives",
            len(archives),
            "model members",
            len(members),
            "distinct tensor files",
            len(set(r["sha256"] for r in members)),
            flush=True,
        )


if __name__ == "__main__":
    main()
