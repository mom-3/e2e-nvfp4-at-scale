"""Inspect all generations and archived members in the earlier chess GRPO experiments."""

import argparse
import ast
import concurrent.futures
import csv
import gzip
import hashlib
import io
import json
import re
import struct
import subprocess
import tarfile
import zipfile
from collections import Counter
from datetime import datetime, timezone

from fetch import CACHE, GC, ROOT

DEST = CACHE / "earlier_grpo"
OUT = ROOT / "results/forensics"
PREFIXES = tuple(
    "gs://memorylayers/" + name
    for name in ("neon-chess-h100-50m", "neon-chess-overnight", "neon-chess-spot")
)
TENSOR = re.compile(
    r"\.(pt|pth|bin|ckpt|safetensors|distcp|dcp|npz|npy|pkl|pickle|h5|gguf|msgpack)$",
    re.IGNORECASE,
)
CONTAINERS = (".tgz", ".tar", ".tar.gz", ".tar.bz2", ".tar.xz", ".zip")


def load_inventory(path):
    records = []
    for line in path.read_text().splitlines():
        match = re.fullmatch(
            r"\s*(\d+)\s+(\S+)\s+(gs://\S+)#(\d+)\s+metageneration=\d+", line
        )
        if match:
            size, stamp, uri, generation = match.groups()
            records.append(
                {
                    "bytes": int(size),
                    "time": stamp,
                    "uri": uri,
                    "generation": generation,
                }
            )
        elif "gs://" in line and not line.endswith(":"):
            raise ValueError(line)
    return records


def download(record):
    uri = record["uri"]
    target = DEST / record["generation"] / uri.rsplit("/", 1)[-1]
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists() or target.stat().st_size != record["bytes"]:
        part = target.with_name(target.name + ".part")
        subprocess.run(
            [*GC, "cp", "--quiet", uri + "#" + record["generation"], str(part)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if part.stat().st_size != record["bytes"]:
            raise ValueError(f"Incomplete download of {uri}")
        part.replace(target)
    return target


def archive_members(content, name):
    if name.endswith(".zip"):
        with zipfile.ZipFile(content) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                yield member.filename, member.file_size
                if member.filename.endswith(CONTAINERS):
                    with zf.open(member) as nested:
                        for child, size in archive_members(
                            io.BytesIO(nested.read()), member.filename
                        ):
                            yield member.filename + "!" + child, size
    else:
        with tarfile.open(
            name=None if hasattr(content, "read") else str(content),
            fileobj=content if hasattr(content, "read") else None,
            mode="r:*",
        ) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                yield member.name, member.size
                if member.name.endswith(CONTAINERS):
                    with tar.extractfile(member) as nested:
                        for child, size in archive_members(
                            io.BytesIO(nested.read()), member.name
                        ):
                            yield member.name + "!" + child, size


def scores(data):
    metrics = data["metrics"]
    results = {}
    for k in (1, 8):
        hits = sum(
            metrics[f"val-chess/{t}/pass@{k}"] * metrics[f"val-chess/{t}/puzzles"]
            for t in ("B3", "B4")
        )
        puzzles = sum(metrics[f"val-chess/{t}/puzzles"] for t in ("B3", "B4"))
        results[f"b34_p{k}"] = hits / puzzles
        results[f"overall_p{k}"] = metrics[f"val-chess/overall/pass@{k}"]
    return results


def describe_npy(path, member):
    with tarfile.open(path) as archive, archive.extractfile(member) as f:
        magic = f.read(8)
        if magic != b"\x93NUMPY\x01\x00":
            raise ValueError(f"Unexpected NPY encoding in {member}")
        header = ast.literal_eval(
            f.read(struct.unpack("<H", f.read(2))[0]).decode("ascii")
        )
        data = f.read()
        return {
            "dtype": header["descr"],
            "shape": header["shape"],
            "data_sha256": hashlib.sha256(data).hexdigest(),
        }


def parquet_train_rows(path, members):
    import pyarrow.parquet as pq

    for name, _ in members:
        if name.endswith("data/rl-train.parquet"):
            with tarfile.open(path) as archive, archive.extractfile(name) as f:
                payload = f.read()
            return {
                "rows": pq.read_metadata(io.BytesIO(payload)).num_rows,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved-inventory", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    listing = DEST / "all_versions.txt"
    if not args.saved_inventory:
        contents = subprocess.check_output(
            [*GC, "ls", "--long", "--all-versions", *(p + "/**" for p in PREFIXES)]
        )
        listing.write_bytes(contents)
    records = load_inventory(listing)
    earlier = [r for r in records if "/20261204/grpo" in r["uri"]]
    with gzip.open(OUT / "earlier_grpo_gcs_objects.csv.gz", "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["bytes", "time", "uri", "generation"])
        writer.writeheader()
        writer.writerows(earlier)
    groups = Counter(r["uri"].split("/")[5] for r in earlier)
    direct = [r for r in earlier if TENSOR.search(r["uri"])]
    archives = [r for r in earlier if r["uri"].endswith(CONTAINERS)]
    # Inspect the ambiguous source bundles in the two older sibling prefixes as well.
    archives += [
        r
        for r in records
        if r["uri"].startswith(PREFIXES[1:]) and "/bundle-" in r["uri"]
    ]
    paired = []
    for r in earlier:
        path = r["uri"].split("/20261204/")[1].split("/")
        if path[0] not in ("grpo-160", "grpo-long-160"):
            continue
        if (path[1] == "sft-baseline" and path[-1] == "full_eval.json") or (
            path[1] in ("bf16", "e4m3", "nvfp4")
            and path[2] == "lag-0"
            and path[-1] in ("full_eval.json", "metrics.jsonl")
        ):
            paired.append(r)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(download, archives + direct + paired))
    local = {r["uri"]: f for r, f in zip(archives + direct + paired, files)}
    info, manifests = [], []
    for r in archives:
        path = local[r["uri"]]
        members = list(archive_members(path, path.name))
        hits = [
            {"name": n, "bytes": s}
            for n, s in members
            if TENSOR.search(n) or "/global_step_" in n
        ]
        for hit in hits:
            if hit["name"].endswith(".npy") and "!" not in hit["name"]:
                hit.update(describe_npy(path, hit["name"]))
        info.append(
            dict(
                **r,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                file_members=len(members),
                tensor_candidates=hits,
                training_parquet=parquet_train_rows(path, members),
            )
        )
        manifests.extend((r["uri"], r["generation"], n, s) for n, s in members)
    with gzip.open(OUT / "earlier_grpo_archive_members.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("uri", "generation", "member", "bytes"))
        writer.writerows(manifests)
    report = {
        "listed_at": datetime.fromtimestamp(
            listing.stat().st_mtime, timezone.utc
        ).isoformat(),
        "listed_prefixes": PREFIXES,
        "versioned_object_count": len(records),
        "experiment_object_counts": groups,
        "standalone_candidates": direct,
        "archives": info,
        "matched_scalar_sources": paired,
    }
    (OUT / "earlier_grpo_inventory.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    rows = []
    for experiment in ("grpo-160", "grpo-long-160"):
        base = f"{PREFIXES[0]}/20261204/{experiment}/"
        for precision in ("bf16", "e4m3", "nvfp4"):
            endpoint = base + precision + "/lag-0/seed-42/"
            before = json.loads(
                local[
                    base + "sft-baseline/" + precision + "/full_eval.json"
                ].read_text()
            )
            after = json.loads(local[endpoint + "full_eval.json"].read_text())
            assert before["checkpoint_step"] == 0 and after["checkpoint_step"] == 160
            assert before["samples_per_puzzle"] == after["samples_per_puzzle"] == 8
            history = {
                r["step"]: r
                for line in local[endpoint + "metrics.jsonl"].read_text().splitlines()
                if (r := json.loads(line)).get("step", 0) > 0
            }
            assert set(history) == set(range(1, 161))
            initial, final = scores(before), scores(after)
            rows.append(
                dict(
                    experiment=experiment,
                    precision=precision,
                    updates=160,
                    seed=after["seed"],
                    first_behavior_k3=history[1]["rollout_corr/kl_k3"],
                    mean_behavior_k3=sum(
                        r["rollout_corr/kl_k3"] for r in history.values()
                    )
                    / 160,
                    **{"sft_" + k: v for k, v in initial.items()},
                    **{"rl_" + k: v for k, v in final.items()},
                    **{"gain_" + k: final[k] - v for k, v in initial.items()},
                )
            )
    with (OUT / "earlier_grpo_lag0.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"{len(earlier)} earlier experiment object generations; {len(archives)} archives; "
        f"{len(manifests)} members; {len(direct)} direct tensor candidates; "
        f"{sum(len(r['tensor_candidates']) for r in info)} archive tensor candidates"
    )


if __name__ == "__main__":
    main()
