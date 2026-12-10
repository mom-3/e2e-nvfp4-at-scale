"""Measure actual WSD branch-to-anneal and two SFT windows in the GCS archives."""

import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from fetch import CACHE, ROOT
from weights import representation, ss
from pretrain_archive_inventory import BASE, OUT, rows


class Archive:
    def __init__(self, path):
        self.path = Path(path)
        with tarfile.open(self.path, "r:") as t:
            self.models = {
                Path(m.name).parent.name: (m.name, m.offset_data, m.size)
                for m in t
                if m.isfile()
                and m.name.endswith("model.safetensors")
                and "optimizer_states/" not in m.name
            }

    def model(self, step):
        member, offset, size = self.models[step]
        tag = hashlib.sha256((str(self.path) + member).encode()).hexdigest()[:24]
        dest = BASE / "tensor_files" / (tag + ".safetensors")
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_suffix(".part")
            with self.path.open("rb") as src, partial.open("wb") as out:
                src.seek(offset)
                remaining = size
                while remaining:
                    block = src.read(min(4 * 1024 * 1024, remaining))
                    if not block:
                        raise EOFError(self.path)
                    out.write(block)
                    remaining -= len(block)
            partial.replace(dest)
        assert dest.stat().st_size == size
        return dest


def read(path):
    return {
        k.removeprefix("_orig_mod."): v
        for k, v in load_file(path).items()
        if k.endswith("_proj.weight")
    }


def metrics(before, after, native, layer):
    w, y = before.float(), after.float()
    a, c, s, _, _ = representation(w)
    b, d, t, _, _ = representation(y)
    delta = y - w
    decoded = b - a
    native_delta = decoded if native == "nvfp4" else y.bfloat16().float() - w.bfloat16().float()
    return dict(
        layer=layer,
        n=w.numel(),
        initial2=ss(w),
        final2=ss(y),
        error02=ss(w - a),
        error12=ss(y - b),
        delta2=ss(delta),
        decoded2=ss(decoded),
        dot=(delta.double() * decoded).sum().item(),
        native2=ss(native_delta),
        native_dot=(delta.double() * native_delta).sum().item(),
        flips=int((c != d).sum()),
        decoded_changes=int((a != b).sum()),
        scale_flips=int((s != t).sum()),
        blocks=s.numel(),
    )


def run_pair(before, after, meta, detail, summary):
    a, b = read(before), read(after)
    assert a.keys() == b.keys()
    records = [metrics(x, b[k], meta["precision"], k) for k, x in a.items()]
    with detail.open("a") as fp:
        writer = csv.DictWriter(fp, [*meta, *records[0]], lineterminator="\n")
        if fp.tell() == 0:
            writer.writeheader()
        writer.writerows([{**meta, **r} for r in records])
    t = {k: sum(r[k] for r in records) for k in records[0] if k != "layer"}
    allw = dict(
        **meta,
        matrices=len(records),
        n=t["n"],
        master_delta=np.sqrt(t["delta2"]),
        relative_update=np.sqrt(t["delta2"] / t["initial2"]),
        snr_before=np.sqrt(t["initial2"] / t["error02"]),
        snr_after=np.sqrt(t["final2"] / t["error12"]),
        delta_over_error=np.sqrt(t["delta2"] / t["error02"]),
        nv_code_flip=t["flips"] / t["n"],
        nv_value_change=t["decoded_changes"] / t["n"],
        scale_flip=t["scale_flips"] / t["blocks"],
        native_amp=np.sqrt(t["native2"] / t["delta2"]),
        native_cos=t["native_dot"] / np.sqrt(t["delta2"] * t["native2"]),
    )
    with summary.open("a") as fp:
        writer = csv.DictWriter(fp, allw.keys(), lineterminator="\n")
        if fp.tell() == 0:
            writer.writeheader()
        writer.writerow(allw)
    print(meta["experiment"], meta["name"], round(100 * allw["nv_code_flip"], 3), flush=True)


def main(kind):
    torch.set_num_threads(1)
    archives = {
        r["object"]: Archive(r["archive_path"]) for r in rows(OUT / "pretrain_archives.csv")
    }
    mainlines = {
        r["branch"].split("-")[0]: archives["20261208/" + r["archive"]]
        for r in rows(ROOT / "results/pavel_repro/mainline_receipts.csv")
        if "nvfp4" in r["branch"]
    }
    extra = OUT / ("pretrain_" + kind + "_layers.csv")
    results = OUT / ("pretrain_" + kind + "_summary.csv")
    # Atomic local replacement on a completed run.
    detail = extra.with_suffix(".csv.tmp")
    output = results.with_suffix(".csv.tmp")
    detail.write_text("")
    output.write_text("")
    if kind == "anneal":
        schedules = {}
        for r in rows(ROOT / "results/pavel_repro/nvfp4_budgets.csv"):
            name = r["size"] + "_" + r["label"] + "_" + r["schedule"]
            step = "final" if "latest/" in r["archive"] else "step_" + r["base_steps"]
            before = mainlines[r["size"]].model(step)
            after = archives["20261208/" + r["archive"]].model("final")
            meta = dict(
                experiment="wsd_to_anneal",
                name=name,
                precision="nvfp4",
                start_step=r["base_steps"],
                duration=r["anneal_steps"],
                val_loss=r["loss"],
            )
            run_pair(before, after, meta, detail, output)
            if r["size"] == "50m" and r["label"] == "0.92B":
                schedules[r["schedule"]] = (before, after)
        a, l = schedules["linear"]
        b, s = schedules["1-sqrt"]
        assert a == b
        meta = dict(
            experiment="schedule_split",
            name="50m_0.92B_linear_to_1sqrt",
            precision="nvfp4",
            start_step=1754,
            duration=175,
            val_loss="",
        )
        run_pair(l, s, meta, detail, output)
        w, linear, sqrt = read(a), read(l), read(s)
        ll = rr = dot = 0.0
        for k, v in w.items():
            left = linear[k].float() - v.float()
            right = sqrt[k].float() - v.float()
            ll += ss(left)
            rr += ss(right)
            dot += (left.double() * right).sum().item()
        (OUT / "pretrain_schedule_pair.json").write_text(
            json.dumps(
                dict(
                    cosine=dot / np.sqrt(ll * rr), one_sqrt_over_linear_update_norm=np.sqrt(rr / ll)
                ),
                indent=2,
            )
            + "\n"
        )
    else:
        for r in json.loads((ROOT / "results/sft_manifest_18.json").read_text())["checkpoints"]:
            name = r["name"]
            archive = archives["20261208/sft/" + name + "/sft_final.tar"]
            for exp, start, duration, source, epoch in [
                ("sft_first100", 0, 100, CACHE / name / "pt/model.safetensors", "step_100"),
                ("sft_last72", 1500, 72, archive.model("step_1500"), "final"),
            ]:
                run_pair(
                    source,
                    archive.model(epoch),
                    dict(
                        experiment=exp,
                        name=name,
                        precision=r["precision"],
                        start_step=start,
                        duration=duration,
                        val_loss="",
                    ),
                    detail,
                    output,
                )
    detail.replace(extra)
    output.replace(results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=["anneal", "sft"])
    main(ap.parse_args().kind)
