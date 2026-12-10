"""Fixed-block census across all archived model exports, with exact tensor-wide scales."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

from pretrain_archive_inventory import BASE, OUT, rows, write
from weights import LEVELS, e4mx, representation

BLOCKS = 128


def sample(q_input, outer):
    target = q_input / outer
    scale = e4mx(target.abs().amax(dim=-1, keepdim=True) / 6, 3)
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
    decoded = (LEVELS[code] * z.sign() * scale * outer).bfloat16().float()
    return decoded, code, scale


def stats(file, row, check):
    with file.open("rb") as source:
        source.seek(int(row["offset"]))
        length = struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(length))
        first = source.tell()
    W2 = E2 = zeros = fullcode = blocks = n = draws = 0.0
    for key, meta in header.items():
        if not key.endswith("_proj.weight"):
            continue
        assert meta["dtype"] == "F32", (file, meta)
        mat = np.memmap(
            file,
            mode="r",
            dtype="<f4",
            offset=first + meta["data_offsets"][0],
            shape=tuple(meta["shape"]),
        )
        count = mat.size // 16
        # The same projection and shape use identical blocks in every checkpoint and lineage.
        key = key.removeprefix("_orig_mod.")
        seed = int.from_bytes(
            hashlib.sha256((key + str(mat.shape)).encode()).digest()[:8], "little"
        )
        idx = np.sort(
            np.random.default_rng(seed).choice(count, size=min(count, BLOCKS), replace=False)
        )
        x = torch.from_numpy(mat.reshape(-1, 16)[idx].copy())
        outer = np.float32(max(float(mat.max()), -float(mat.min()))) / np.float32(2688.0)
        dq, c, s = sample(x, float(max(outer, np.finfo(np.float32).tiny)))
        if check:
            exact, ec, sc, _, _ = representation(torch.from_numpy(mat.copy()))
            assert torch.equal(dq, exact.reshape(-1, 16)[idx])
            assert torch.equal(c, ec.reshape(-1, 16)[idx].abs())
            assert torch.equal(s, sc[idx])
            check = False
        weight = count / len(idx)
        W2 += weight * x.double().square().sum().item()
        E2 += weight * (x - dq).double().square().sum().item()
        zeros += weight * (c == 0).sum().item()
        fullcode += weight * (c == 7).sum().item()
        blocks += weight * (s == 448).sum().item()
        n += mat.size
        draws += len(idx)
        del mat
    assert n > 0
    return dict(
        n=int(n),
        sampled_blocks=int(draws),
        sampled_weights=int(draws * 16),
        estimated_snr=(W2 / E2) ** 0.5,
        estimated_projection_norm=W2**0.5,
        estimated_zero_code=zeros / n,
        estimated_top_code=fullcode / n,
        estimated_top_scale=blocks / (n // 16),
    )


def main(partition=None):
    torch.set_num_threads(1)
    archives = {a["object"]: Path(a["archive_path"]) for a in rows(OUT / "pretrain_archives.csv")}
    data = rows(OUT / "pretrain_archive_members.csv")
    cache_dir = BASE / "block_trace_v1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    groups = sorted(data, key=lambda m: (m["object"], int(m["offset"])))
    unique = {row["sha256"]: row for row in reversed(groups)}
    if partition:
        index, total = map(int, partition.split("/"))
        assert 0 <= index < total
    else:
        index, total = 0, 1
    first_by_stage = {}
    for row in groups:
        first_by_stage.setdefault(row["stage"], row["sha256"])
    for digest, row in unique.items():
        if int(digest[:12], 16) % total != index:
            continue
        cache_file = cache_dir / (digest + ".json")
        if cache_file.is_file():
            continue
        metrics = stats(archives[row["object"]], row, digest == first_by_stage[row["stage"]])
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(metrics))
        tmp.replace(cache_file)
    if partition:
        return
    out = []
    for row in groups:
        digest = row["sha256"]
        out.append(
            dict(
                stage=row["stage"],
                object=row["object"],
                member=row["member"],
                sha256=digest,
                **json.loads((cache_dir / (digest + ".json")).read_text()),
            )
        )
    write("pretrain_block_trace.csv", out)
    print(len(out), len(unique), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--partition", help="optional zero-based INDEX/TOTAL for parallel cache filling"
    )
    main(ap.parse_args().partition)
