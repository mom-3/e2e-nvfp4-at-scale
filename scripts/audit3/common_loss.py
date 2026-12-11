"""Score linear anneals or a Pavel BF16 control with the archived BF16 batching rule."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
RECEIPTS = ROOT / "results/pavel_repro/nvfp4_budgets.csv"
BUCKET = "gs://memorylayers/neon-chess-h100-50m/20261208"
REV = "81064f21579377904e99259e07c2bd40ffc54805"
QUANT_REV = "03d3438c18e4d6c9e8c55372c3065ffea1add2c6"
SHARDS = {
    "10733": (
        "0000",
        "1b20a2c86441dd22fc90460406b96e3616ac9095732106c389b2f5eb2d30cbca",
    ),
    "45997": (
        "0005",
        "0f32498f8c4d2005061690f251ac31ef70b29ba054694fd441f0750058991d2d",
    ),
    "45998": (
        "0005",
        "2ae14c5086695273c1c43b2dcefe707e9beb834bdf322957d9c15996b2b2d858",
    ),
}


def shard(cache, number):
    folder, digest = SHARDS[number]
    filename = f"raw.{number}.npy"
    path = cache / filename
    if not path.exists():
        url = f"https://huggingface.co/datasets/pavelslab-nyu/pretrain_v1_54B/resolve/{REV}/shard_{folder}/{filename}"
        with (
            urllib.request.urlopen(url) as response,
            tempfile.NamedTemporaryFile(dir=cache) as tmp,
        ):
            shutil.copyfileobj(response, tmp)
            tmp.flush()
            if hashlib.sha256(Path(tmp.name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Bad HF download: {filename}")
            shutil.copyfile(tmp.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Shard digest mismatch: {path}")
    ids = np.load(path, allow_pickle=False)
    return torch.from_numpy(
        ids[: len(ids) // 1024 * 1024].reshape(-1, 1024).astype("int64")
    )


def stage(cache, row):
    dest = cache / (row["size"] + "_" + row["label"])
    if dest.is_dir():
        return dest
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        root = Path(temporary)
        archive_path = root / "download.tar"
        subprocess.run(
            [
                "/snap/bin/gcloud",
                "storage",
                "cp",
                "--quiet",
                "--account=tpu-runner@memory-layers.iam.gserviceaccount.com",
                BUCKET + "/" + row["archive"],
                str(archive_path),
            ],
            check=True,
        )
        out = root / "model"
        out.mkdir()
        with tarfile.open(archive_path) as archive:
            for filename in ("config.json", "model.safetensors"):
                (member,) = [
                    m
                    for m in archive.getmembers()
                    if m.isfile() and Path(m.name).parts[-2:] == ("final", filename)
                ]
                with (out / filename).open("wb") as f:
                    shutil.copyfileobj(archive.extractfile(member), f)
        out.rename(dest)
    return dest


def install_quant_source(path):
    # These two modules are identical at both deployed anneal revisions.
    dest = path / "llm_tokens/chess"
    dest.mkdir(parents=True)
    for directory in [dest, dest.parent]:
        (directory / "__init__.py").touch()
    for filename in ["projection_precision.py", "triton_quant.py"]:
        module = "llm_tokens/chess/" + filename
        (dest / filename).write_bytes(
            subprocess.check_output(["git", "show", QUANT_REV + ":" + module], cwd=ROOT)
        )
    sys.path.insert(0, str(path))


def load_model(path, precision):
    if precision == "bf16":
        model, info = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, output_loading_info=True
        )
        if any(
            info[k]
            for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ):
            raise ValueError(info)
        return model
    from llm_tokens.chess.projection_precision import prepare_training_model

    raw = json.loads((path / "config.json").read_text())
    # 5.x archives encode the original PT base only in rope_parameters. Translate to 4.x.
    base = raw.get("rope_theta", (raw.get("rope_parameters") or {}).get("rope_theta"))
    if base != 1_000_000 or raw.get("rope_scaling") or raw["vocab_size"] != 81:
        raise ValueError(f"Unexpected PT configuration: {path}")
    cfg = AutoConfig.from_pretrained(path, rope_theta=base)
    model = AutoModelForCausalLM.from_config(
        cfg, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    weights = load_file(str(path / "model.safetensors"))
    weights = {k.removeprefix("_orig_mod."): v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True)
    prepare_training_model(model, "nvfp4", "adamw", backward_mode="bf16")
    return model


@torch.no_grad()
def score(model, blocks, device, limit):
    losses = []
    for start in range(0, min(len(blocks), 64 * 32), 64):
        x = blocks[start : start + 64].to(device)
        losses.append(model(input_ids=x, labels=x).loss.item())
        if len(losses) == limit:
            break
    return losses


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    source = ap.add_mutually_exclusive_group()
    source.add_argument(
        "--checkpoint", type=Path, help="local HF model with config and safetensors"
    )
    source.add_argument(
        "--bf16-grid",
        action="store_true",
        help="stage and score the 27 pinned Pavel parents",
    )
    source.add_argument(
        "--only", help="one linear fork, e.g. 5m_2.2B (default: all 17)"
    )
    ap.add_argument("--precision", choices=["bf16", "nvfp4"], default="nvfp4")
    ap.add_argument("--shards", nargs="+", choices=SHARDS, default=["10733"])
    ap.add_argument(
        "--extra-shard",
        type=Path,
        action="append",
        default=[],
        help="also score this independent 1D token shard under the same loop",
    )
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument(
        "--batches", type=int, default=32, choices=range(1, 33), metavar="1..32"
    )
    ap.add_argument(
        "--prepare-only",
        action="store_true",
        help="cache inputs without loading a model",
    )
    args = ap.parse_args()
    if args.bf16_grid:
        args.precision = "bf16"
    if args.precision == "bf16" and not (args.checkpoint or args.bf16_grid):
        ap.error("provide a Pavel HF model directory with --checkpoint for BF16")
    args.cache.mkdir(parents=True, exist_ok=True)
    inputs = {n: shard(args.cache, n) for n in args.shards}
    shard_hashes = {n: SHARDS[n][1] for n in args.shards}
    for path in args.extra_shard:
        ids = np.load(path, allow_pickle=False)
        if ids.ndim != 1 or len(ids) < 1024 or not np.issubdtype(ids.dtype, np.integer):
            ap.error(f"invalid 1D token shard: {path}")
        inputs[str(path)] = torch.from_numpy(
            ids[: len(ids) // 1024 * 1024].reshape(-1, 1024).astype("int64")
        )
        shard_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = [
        r
        for r in csv.DictReader(RECEIPTS.read_text().splitlines())
        if r["schedule"] == "linear"
    ]
    if len(rows) != 17:
        raise ValueError("Expected the 17 linear forks")
    if args.only:
        rows = [r for r in rows if r["size"] + "_" + r["label"] == args.only]
        if len(rows) != 1:
            ap.error("no unique fork for --only")
    if args.bf16_grid:
        from huggingface_hub import snapshot_download

        cards = json.loads((ROOT / "results/pavel_bf16_val_loss_27.json").read_text())
        names = [r["ckpt"] for r in cards]
        dest = args.cache / "pavel"
        snapshot_download(
            "pavelslab-nyu/Chess-Pretrain-Models",
            revision="febdb56dda84459f7d0056581b22ace1f03df7d6",
            allow_patterns=[
                f"{n}/{f}" for n in names for f in ("config.json", "model.safetensors")
            ],
            local_dir=dest,
        )
        jobs = [(n, dest / n) for n in names]
    elif args.checkpoint:
        jobs = [(str(args.checkpoint), args.checkpoint)]
    else:
        jobs = [(r["archive"], stage(args.cache, r)) for r in rows]
    if args.prepare_only:
        return
    if transformers.__version__ != "4.51.3":
        ap.error("use transformers==4.51.3 for the standardized cross-family replay")
    with tempfile.TemporaryDirectory() as temp:
        if args.precision == "nvfp4":
            install_quant_source(Path(temp))
        for identity, path in jobs:
            weight_sha = hashlib.sha256(
                (path / "model.safetensors").read_bytes()
            ).hexdigest()
            model = load_model(path, args.precision).eval().to(args.device)
            for n, blocks in inputs.items():
                losses = score(model, blocks, args.device, args.batches)
                print(
                    json.dumps(
                        {
                            "checkpoint": identity,
                            "precision": args.precision,
                            "shard": n,
                            "shard_sha256": shard_hashes[n],
                            "device": args.device,
                            "hardware": torch.cuda.get_device_name()
                            if args.device == "cuda"
                            else platform.machine(),
                            "transformers": transformers.__version__,
                            "torch": torch.__version__,
                            "weight_sha256": weight_sha,
                            "blocks": min(len(blocks), len(losses) * 64),
                            "batches": len(losses),
                            "complete": len(losses)
                            == min(32, (len(blocks) + 63) // 64),
                            "losses": losses,
                            "val_loss": sum(losses) / len(losses),
                        },
                        allow_nan=False,
                    ),
                    flush=True,
                )
            del model


if __name__ == "__main__":
    main()
