"""Verify final/latest aliases independent of safetensors headers and torch.compile prefixes."""

import hashlib
import json
import struct
from pathlib import Path

from pretrain_archive_inventory import OUT, rows, write


def digest(stream, member):
    start = int(member["offset"])
    stream.seek(start)
    header_length = struct.unpack("<Q", stream.read(8))[0]
    header = json.loads(stream.read(header_length))
    sh = hashlib.sha256()
    keys = {k.removeprefix("_orig_mod."): v for k, v in header.items() if k != "__metadata__"}
    assert len(keys) == sum(k != "__metadata__" for k in header)
    if "lm_head.weight" in keys and "model.embed_tokens.weight" in keys:

        def same_value(a, b):
            if (a["shape"], a["dtype"]) != (b["shape"], b["dtype"]):
                return False
            values = []
            for v in (a, b):
                lo, hi = v["data_offsets"]
                stream.seek(start + 8 + header_length + lo)
                values.append(stream.read(hi - lo))
            return values[0] == values[1]

        if same_value(keys["lm_head.weight"], keys["model.embed_tokens.weight"]):
            del keys["lm_head.weight"]
    for key, v in sorted(keys.items()):
        sh.update(json.dumps([key, v["dtype"], v["shape"]], separators=(",", ":")).encode() + b"\0")
        lo, hi = v["data_offsets"]
        stream.seek(start + 8 + header_length + lo)
        remaining = hi - lo
        while remaining:
            data = stream.read(min(4 * 1024**2, remaining))
            if not data:
                raise EOFError(key)
            sh.update(data)
            remaining -= len(data)
    return sh.hexdigest(), len(keys)


def main():
    members = rows(OUT / "pretrain_archive_members.csv")
    by_archive = {}
    for m in members:
        if m["directory"] in ("final", "latest", "latest_ckpt", "step_1572"):
            by_archive.setdefault(m["object"], {})[m["directory"]] = m
    archives = {r["object"]: Path(r["archive_path"]) for r in rows(OUT / "pretrain_archives.csv")}
    out = []
    for obj, group in by_archive.items():
        if "final" not in group:
            continue
        compare = {k: v for k, v in group.items() if k != "final"}
        if not compare:
            continue
        with archives[obj].open("rb") as f:
            final = group["final"]
            canonical, nt = digest(f, final)
            for label, member in compare.items():
                raw_equal = member["sha256"] == final["sha256"]
                other, other_n = (canonical, nt) if raw_equal else digest(f, member)
                out.append(
                    dict(
                        object=obj,
                        other=label,
                        raw_sha_equal=raw_equal,
                        tensors_identical=canonical == other,
                        final_keys=nt,
                        other_keys=other_n,
                        final_canonical_sha256=canonical,
                        other_canonical_sha256=other,
                    )
                )
    write("pretrain_aliases.csv", out)


if __name__ == "__main__":
    main()
