"""Cross-check pretrained/SFT archive coverage and calibrate the longitudinal block sample."""

import hashlib
import json
import re
from pathlib import Path
from statistics import median

from fetch import PREFIX, ROOT
from pretrain_archive_inventory import OUT, rows


def source_receipts():
    paths = [
        Path("/tmp/startup-wsd-anneal-5m10m.sh"),
        Path("/tmp/startup-anneal-20m50m.sh"),
        Path("/tmp/startup-anneal-50m.sh"),
    ]
    result = []
    for path in paths:
        if not path.is_file():
            continue
        body = path.read_bytes()
        matches = []
        for lineno, line in enumerate(body.decode().splitlines(), 1):
            match = re.search(r"gs://\S+/wsd-pretrain/\S+/final\.tar", line)
            if match:
                matches.append(dict(line=lineno, source=match.group(0)))
        result.append(
            dict(file=str(path), sha256=hashlib.sha256(body).hexdigest(), sources=matches)
        )
    return result


def main():
    objs = rows(OUT / "pretrain_archives.csv")
    models = rows(OUT / "pretrain_archive_members.csv")
    traces = rows(OUT / "pretrain_block_trace.csv")
    aliases = rows(OUT / "pretrain_aliases.csv")
    assert {(m["object"], m["member"], m["sha256"]) for m in traces} == {
        (m["object"], m["member"], m["sha256"]) for m in models
    }
    all_stages = sorted({r["stage"] for r in objs})
    stages = {}
    for stage in all_stages:
        bundles = [r for r in objs if r["stage"] == stage]
        group = [r for r in traces if r["stage"] == stage]
        stages[stage] = dict(
            archives=len(bundles),
            archive_bytes=sum(int(r["bytes"]) for r in bundles),
            members=len(group),
            distinct_file_hashes=len({m["sha256"] for m in group}),
            estimated_snr_range=[
                min(float(r["estimated_snr"]) for r in group),
                max(float(r["estimated_snr"]) for r in group),
            ],
        )
    manifest = json.loads((ROOT / "results/sft_manifest_18.json").read_text())["checkpoints"]
    assert len(manifest) == 18
    parent_manifest = {
        r["name"]: r for r in rows(OUT / "checkpoint_inventory.csv") if r["stage"] == "sft"
    }
    precise = {
        r["name"]: float(r["snr"])
        for r in rows(OUT / "weight_summary.csv")
        if r["transition"] == "pt_sft"
    }
    ends = []
    for r in manifest:
        obj = r["gcs_uri"].removeprefix(PREFIX + "/")
        final = next(
            m
            for m in traces
            if m["object"] == obj and m["member"].endswith("final/model.safetensors")
        )
        assert final["sha256"] == parent_manifest[r["name"]]["sha256"]
        sampled = float(final["estimated_snr"])
        exact = precise[r["name"]]
        ends.append(
            dict(
                name=r["name"],
                exact_snr=exact,
                sampled_snr=sampled,
                abs_relative_error=abs(sampled / exact - 1),
            )
        )
    errors = [r["abs_relative_error"] for r in ends]
    result = dict(
        named_prefix=PREFIX,
        stages=stages,
        archives=len(objs),
        raw_model_entries=len(models),
        distinct_file_hashes=len({m["sha256"] for m in models}),
        alias_checks=len(aliases),
        canonical_alias_matches=sum(r["tensors_identical"] == "True" for r in aliases),
        bytewise_alias_matches=sum(r["raw_sha_equal"] == "True" for r in aliases),
        additional_dec03_predecessor_archives=sum(
            r["family"] == "dec03_spot" for r in rows(OUT / "pretrain_legacy_endpoints.csv")
        ),
        sft_final_count=len(ends),
        sft_block_sample_abs_relative_snr_error_median=median(errors),
        sft_block_sample_abs_relative_snr_error_max=max(errors),
        sft_ends=ends,
        anneal_launcher_receipts=source_receipts(),
    )
    (OUT / "pretrain_coverage.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
