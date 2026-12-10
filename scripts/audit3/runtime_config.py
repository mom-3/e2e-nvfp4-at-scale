"""Replay the Stage 2 HF loader and SFT's pre-instantiation YaRN edit on real exports."""

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def frequencies(model):
    rotary = model.model.rotary_emb
    values = rotary.inv_freq.detach().cpu().float()
    return {
        "theta": model.config.rope_theta,
        "rope_type": rotary.rope_type,
        "inv_freq": values.tolist(),
        "attention_scaling": float(rotary.attention_scaling),
    }


def replay(parent, name):
    from llm_tokens.chess.projection_precision import prepare_training_model
    from llm_tokens.chess.xla_ops import restore_tied_embeddings

    pt, sft = parent / name / "pt", parent / name / "sft"
    # Match the actual final member, including archives which also contain epoch saves.
    with tarfile.open(sft / "sft_final.tar") as archive:
        members = {Path(m.name): m for m in archive if m.isfile()}
        (folder,) = [
            p.parent for p in members if p.parts[-2:] == ("final", "config.json")
        ]
        hashes = {}
        for filename in ("config.json", "model.safetensors"):
            archived = hashlib.sha256(
                archive.extractfile(members[folder / filename]).read()
            ).hexdigest()
            if archived != hashlib.sha256((sft / filename).read_bytes()).hexdigest():
                raise ValueError(
                    f"{name}: extracted {filename} differs from GCS archive"
                )
            hashes[filename] = archived

    config = AutoConfig.from_pretrained(pt)
    original = config.max_position_embeddings
    config.max_position_embeddings = 3072
    config.rope_scaling = {
        "type": "yarn",
        "factor": 3072 / original,
        "original_max_position_embeddings": original,
    }
    if name.startswith("10m_") and name.endswith("_nvfp4"):
        # The anneal archives retain torch.compile's key prefix.
        from safetensors.torch import load_file

        at_sft = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32)
        state = load_file(str(pt / "model.safetensors"))
        at_sft.load_state_dict(
            {k.removeprefix("_orig_mod."): v for k, v in state.items()}, strict=True
        )
        del state
    else:
        at_sft = AutoModelForCausalLM.from_pretrained(
            pt, config=config, torch_dtype=torch.float32
        )
    during_sft = frequencies(at_sft)
    del at_sft
    parsed = AutoConfig.from_pretrained(sft)
    model = AutoModelForCausalLM.from_pretrained(
        sft, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    prepare_training_model(model, name.split("_")[-1], "adamw")
    restore_tied_embeddings(model)
    during_rl = frequencies(model)
    if during_sft != during_rl:
        raise ValueError(f"{name}: check SFT and RL frequency vectors")
    embed, head = (
        model.get_input_embeddings().weight,
        model.get_output_embeddings().weight,
    )
    ids = torch.tensor([[0, 2, 3, 4, 5, 1]])
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    return {
        "name": name,
        "hashes": hashes,
        "parsed_theta": parsed.rope_theta,
        "sft": during_sft,
        "rl": during_rl,
        "same_parameter": embed is head,
        "same_storage": embed.data_ptr() == head.data_ptr(),
        "weight_max_abs_diff": (embed - head).detach().abs().max().item(),
        "grad_norm_embed": embed.grad.norm().item(),
        "grad_norm_head": head.grad.norm().item(),
        "same_grad_storage": embed.grad.data_ptr() == head.grad.data_ptr(),
        "unique_parameters": sum(p.numel() for p in model.parameters()),
        "head_shape": list(head.shape),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "cache", type=Path, help="layout from scripts/forensics/fetch.py --all-sft"
    )
    ap.add_argument(
        "--pretrain-v5",
        action="store_true",
        help="probe native 20M/50M NVFP4 pretraining rotary buffers",
    )
    args = ap.parse_args()
    if args.pretrain_v5:
        if transformers.__version__ != "5.20.2":
            ap.error("use the archived transformers==5.20.2 release")
        for pt in sorted(args.cache.glob("*_nvfp4/pt")):
            conf = json.loads((pt / "config.json").read_text())
            if conf["transformers_version"] == "5.20.2":
                model = AutoModelForCausalLM.from_pretrained(pt, dtype=torch.float32)
                print(
                    json.dumps(
                        {
                            "name": pt.parent.name,
                            "rope": model.config.rope_parameters,
                            "inv_freq": model.model.rotary_emb.inv_freq.tolist(),
                        }
                    )
                )
        sys.exit(0)
    if transformers.__version__ != "4.51.3":
        ap.error("RL and SFT replay requires transformers==4.51.3")
    torch.set_num_threads(1)
    for row in json.loads((ROOT / "results/sft_manifest_18.json").read_text())[
        "checkpoints"
    ]:
        print(json.dumps(replay(args.cache, row["name"]), allow_nan=False), flush=True)
