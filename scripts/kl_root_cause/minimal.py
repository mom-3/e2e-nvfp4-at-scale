"""Three frozen-policy comparisons on the same four B3/B4 prefixes. Pass a Stage 1 SFT directory."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM

from stage1_source import stage1_projection


@torch.no_grad()
def cached_vs_full(model, ids, mask):
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    begin = ids.size(1) - 6
    full = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, begin:]
    past = model(
        input_ids=ids[:, :begin],
        attention_mask=mask[:, :begin],
        position_ids=pos[:, :begin],
        use_cache=True,
    ).past_key_values
    cached = []
    for i in range(begin, ids.size(1)):
        out = model(
            input_ids=ids[:, i : i + 1],
            attention_mask=mask[:, : i + 1],
            position_ids=pos[:, i : i + 1],
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        cached.append(out.logits)
    log_b = torch.cat(cached, dim=1).double().log_softmax(-1)
    log_l = full.double().log_softmax(-1)
    return (log_b.exp() * (log_b - log_l)).sum(-1).mean().item(), (log_b - log_l).abs().max().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prefixes = [
        x["ids"] for x in json.loads(Path(__file__).with_name("b3b4_prefixes.json").read_text())[:4]
    ]
    width = max(map(len, prefixes))
    ids = torch.tensor([[0] * (width - len(x)) + x for x in prefixes])
    mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in prefixes])
    source = stage1_projection()
    quant = source.quantize
    sdpa = F.scaled_dot_product_attention

    def attention64(q, k, v, attn_mask=None, **kwargs):
        if attn_mask is not None and attn_mask.is_floating_point():
            attn_mask = attn_mask.double()
        with sdpa_kernel(SDPBackend.MATH):
            return sdpa(q.double(), k.double(), v.double(), attn_mask=attn_mask, **kwargs).to(q.dtype)

    for activation, attention in [("nvfp4", sdpa), ("bf16", sdpa), ("nvfp4", attention64)]:

        def operands(x, mode, *, weight):
            return quant(x, "nvfp4" if weight else activation, weight=weight)

        model = AutoModelForCausalLM.from_pretrained(
            args.checkpoint, torch_dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
        ).eval()
        with (
            patch.object(source, "quantize", operands),
            patch.object(F, "scaled_dot_product_attention", attention),
        ):
            source.prepare_training_model(model, "nvfp4", "adamw")
            kl, max_logprob = cached_vs_full(model, ids, mask)
        print(
            f"{activation} activations, {attention.__name__}: KL={kl:.9g}  max |Δ log p|={max_logprob:.9g}",
            flush=True,
        )


if __name__ == "__main__":
    main()
