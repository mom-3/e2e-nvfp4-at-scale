"""Isolate the conflicting legacy/new RoPE base fields in the 20M/50M NVFP4 exports."""

import copy
import json

import torch
from transformers import AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from policy_probe import OUT, CACHE, build, examples, batch, divergence


@torch.no_grad()
def run(name):
    tok = AutoTokenizer.from_pretrained(CACHE / name / "sft", trust_remote_code=True)
    rows = examples(tok, CACHE / "data/benchmark")
    m = build(name, "nvfp4", "nvfp4")
    config = copy.deepcopy(m.config)
    old_base = config.rope_theta
    new_base = config.rope_parameters["rope_theta"]

    def score():
        lp = []
        for i in range(0, len(rows), 4):
            ids, mask, pos = batch(rows[i : i + 4])
            lp.append(
                m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
                .logits[:, -6:]
                .log_softmax(-1)
            )
        return torch.cat(lp)

    native = score()
    idx = len(m.model.rotary_emb.inv_freq) // 2
    old_freq = m.model.rotary_emb.inv_freq[idx].item()
    config.rope_theta = new_base
    m.model.rotary_emb = Qwen3RotaryEmbedding(config)
    changed = score()
    return dict(
        name=name,
        legacy_base=old_base,
        new_base=new_base,
        freq_index=idx,
        old_inv_freq=old_freq,
        new_inv_freq=m.model.rotary_emb.inv_freq[idx].item(),
        kl=divergence(native, changed),
        top1_changed=(native.argmax(-1) != changed.argmax(-1)).float().mean().item(),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    (OUT / "rope_probe.json").write_text(
        json.dumps([run(n) for n in ["20m_11B_nvfp4", "50m_9.2B_nvfp4"]], indent=2) + "\n"
    )
