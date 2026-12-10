"""Materialize and fingerprint the four predecessor checkpoints and the three legacy 50M endpoints."""

import hashlib
import json
import re
import subprocess
import tarfile

import torch

from fetch import GC, PREFIX
from pretrain_archive_inventory import BASE, OUT, rows, write
from pretrain_transition import Archive, read
from weights import representation, ss

SPOT = "gs://memorylayers/neon-chess-spot/1203"


def spot_files():
    listing = subprocess.check_output(
        [*GC, "ls", "--long", "--all-versions", SPOT + "/**"], text=True
    )
    result = []
    for line in listing.splitlines():
        hit = re.match(r"\s*(\d+)\s+(\S+)\s+(gs://\S+/([^/]+)/pretrain.tar.gz)#(\d+)", line)
        if not hit:
            continue
        size, uploaded, uri, name, generation = hit.groups()
        folder = BASE / "spot1203" / name
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / "pretrain.tar.gz"
        if not archive.exists() or archive.stat().st_size != int(size):
            tmp = folder / "pretrain.part"
            subprocess.run([*GC, "cp", "--quiet", uri + "#" + generation, str(tmp)], check=True)
            tmp.replace(archive)
        dest = folder / "model.safetensors"
        # Gzip member offsets are uncompressed offsets, so decompress through tarfile.
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                if member.name.endswith("final/model.safetensors"):
                    content = tar.extractfile(member).read()
                    assert len(content) == member.size
                    dest.write_bytes(content)
                    del content
                if member.name.endswith("final/config.json"):
                    cfg = json.load(tar.extractfile(member))
        result.append((name, "dec03_spot", uri, generation, dest, cfg, None, None))
    assert len(result) == 4
    return result


def main():
    torch.set_num_threads(1)
    sources = spot_files()
    archive_rows = rows(OUT / "pretrain_archives.csv")
    for a in archive_rows:
        if a["stage"] != "legacy_pretrain" or not a["object"].endswith("/pretrain.tar"):
            continue
        precision = a["object"].split("/")[1]
        archive = Archive(a["archive_path"])
        with tarfile.open(a["archive_path"], "r:") as tar:
            config = json.load(tar.extractfile("pretrain/base/final/config.json"))
            f = tar.extractfile("pretrain.log")
            f.seek(max(0, tar.getmember("pretrain.log").size - 96_000))
            logs = f.read().decode(errors="replace")
            matches = re.findall(r"\[eval\] final step (\d+) loss=([\d.]+)", logs)
            step, loss = matches[-1]
        sources.append(
            (
                precision,
                "dec04_50m",
                PREFIX + "/" + a["object"],
                a["generation"],
                archive.model("final"),
                config,
                step,
                loss,
            )
        )
    records = []
    for precision, family, uri, generation, path, cfg, step, loss in sources:
        states = read(path)
        w2 = err2 = 0.0
        max_code = zero = n = 0
        for weight in states.values():
            x = weight.float()
            decoded, code, *_ = representation(x)
            w2 += ss(x)
            err2 += ss(x - decoded)
            max_code += int((code.abs() == 7).sum())
            zero += int((code == 0).sum())
            n += x.numel()
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024**2), b""):
                digest.update(block)
        records.append(
            dict(
                family=family,
                precision=precision,
                source=uri + "#" + generation,
                tensor_sha256=digest.hexdigest(),
                tensor_bytes=path.stat().st_size,
                hidden=cfg["hidden_size"],
                layers=cfg["num_hidden_layers"],
                tied=cfg["tie_word_embeddings"],
                step=step,
                val_loss=loss,
                projection_n=n,
                projection_norm=w2**0.5,
                q_error_norm=err2**0.5,
                nv_snr=(w2 / err2) ** 0.5,
                nv_zero_fraction=zero / n,
                nv_top_fraction=max_code / n,
            )
        )
        print(family, precision, flush=True)
    write("pretrain_legacy_endpoints.csv", records)


if __name__ == "__main__":
    main()
