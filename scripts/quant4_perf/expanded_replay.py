"""Isolated Qwen3/4.51.3 native SDPA experiment. Runs only in this process.

Compare stock DynamicCache with storing identical KV heads at append time.
Synthetic left-padded integer prompts, real SFT. No trainer or checkpoint writes.
"""
import argparse
from contextlib import nullcontext
import json
import hashlib
from pathlib import Path
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, DynamicCache, GenerationConfig
from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from llm_tokens.chess.projection_precision import prepare_training_model


class ExpandedCache(DynamicCache):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit
        self.slabs = []

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        b, heads, q, dim = key_states.shape
        start = self.get_seq_length(layer_idx)
        end = start + q
        assert heads == 4 and dim == 128 and end <= self.limit
        first = layer_idx == len(self.slabs)
        if first or self.slabs[layer_idx].size(-2) < end:
            capacity = min(self.limit, end + 128)
            slab = key_states.new_empty(2, b, heads, 2, capacity, dim)
            if first:
                self.slabs.append(slab)
            else:
                slab[..., :start, :].copy_(self.slabs[layer_idx][..., :start, :])
                self.slabs[layer_idx] = slab
        slab = self.slabs[layer_idx]
        for target, src in zip(slab.unbind(), (key_states, value_states)):
            target[..., start:end, :].copy_(src.unsqueeze(2))
        keys, values = slab.flatten(2, 3)[..., :end, :].unbind()
        if layer_idx == 0:
            self._seen_tokens = end
        if first:
            self.key_cache.append(keys)
            self.value_cache.append(values)
            return key_states, value_states
        self.key_cache[layer_idx] = keys
        self.value_cache[layer_idx] = values
        return keys, values


def expanded_attention(module, query, key, value, attention_mask, **kwargs):
    if key.size(1) == 4:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    assert query.size(2) == 1 and key.size(1) == query.size(1) == 8
    assert kwargs.get("dropout", 0) == 0 and not kwargs.get("is_causal")
    if attention_mask is not None:
        attention_mask = attention_mask[..., :key.size(-2)]
    output = F.scaled_dot_product_attention(query.contiguous(), key, value, attention_mask,
                                            scale=kwargs["scaling"], is_causal=False)
    return output.transpose(1, 2).contiguous(), None


@torch.no_grad()
def main(args):
    assert transformers.__version__ == "4.51.3"
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa_attention_forward
    assert 1 <= args.rows <= 256 and 1 <= args.width and 1 <= args.draws <= 1024
    assert args.width + args.draws <= 2048
    torch.set_num_threads(2)
    device = torch.device(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa")
    options = {"attn_bf16": True} if args.arm in ("B01", "B03") else {}
    prepare_training_model(model, "bf16" if args.arm == "BF" else "nvfp4", "adamw", backward_mode="bf16", **options)
    model.to(device).eval()
    assert model.config.num_hidden_layers == 12 and model.config.vocab_size == 85
    # Exercise heterogeneous left padding. Leave EOS and the environment call to the real sampler.
    ids = (torch.arange(args.rows * args.width).reshape(args.rows, -1) % 77 + 3).to(device)
    mask = (torch.arange(args.width)[None, :] >= torch.arange(args.rows)[:, None] % min(37, args.width)).long().to(device)
    ids = ids.masked_fill(mask == 0, 0)
    cfg = GenerationConfig(do_sample=True, top_k=0, top_p=1., temperature=1., eos_token_id=[1,84], pad_token_id=0)
    def force_length(input_ids, scores):
        scores = scores.clone()
        scores[-1, [1, 84]] = -torch.inf
        if len(scores) > 1 and input_ids.shape[1] == args.width:
            scores[0] = -torch.inf
            scores[0, 84] = 0
        return scores

    def sample(variant, capture):
        limit = args.width + args.draws - 1
        if variant == "expanded":
            cache = ExpandedCache(limit)
        elif args.slab_control:
            from verl.workers.rollout.hf_rollout import _TurnDynamicCache
            cache = _TurnDynamicCache(limit, fused_copy=device.type == "cuda")
        else:
            cache = DynamicCache()
        context = patch.dict(ALL_ATTENTION_FUNCTIONS, {"sdpa": expanded_attention}) if variant == "expanded" else nullcontext()
        with context:
            torch.manual_seed(42)
            out = model.generate(input_ids=ids, attention_mask=mask, past_key_values=cache, generation_config=cfg,
                                 max_new_tokens=args.draws, return_dict_in_generate=capture,
                                 output_logits=capture, output_scores=capture,
                                 logits_processor=[force_length] if args.force_length else None)
        if capture:
            rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
            tokens = out.sequences[:, args.width:]
            scores = torch.stack(out.scores, dim=1)
            selected = scores.log_softmax(-1).gather(-1, tokens.unsqueeze(-1))
            return [x.cpu() for x in (tokens, torch.stack(out.logits), scores, selected, rng)]

    base = sample("control", True)
    other = sample("expanded", True)
    for field, a, b in zip(("tokens", "raw_logits", "scores", "chosen", "rng"), base, other):
        assert a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8),
                                                                          b.contiguous().view(torch.uint8)), field
    proof = {field: hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
             for field, t in zip(("tokens", "raw_logits", "scores", "chosen", "rng"), base)}
    print(json.dumps(dict(arm=args.arm, device=str(device), torch=str(torch.__version__), hf=transformers.__version__,
                          forced=args.force_length, slab_control=args.slab_control, rows=args.rows, width=args.width,
                          draws=base[0].size(1), exact_score_cells=base[2].numel(), sha256=proof)), flush=True)
    if args.force_length:
        assert base[0].size(1) == args.draws
        if args.rows > 1:
            assert base[0][0, 0] == 84 and (base[0][0, 1:] == 0).all()
    if args.trace:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        for variant in ("control", "expanded"):
            with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
                sample(variant, False)
            prof.export_chrome_trace(str(args.trace) + "." + variant + ".json")
            interesting = {"aten::" + op for op in ("mm", "scaled_dot_product_attention", "cat", "mean", "rsqrt",
                                                     "_local_scalar_dense", "cumsum", "multinomial")}
            print(json.dumps(dict(variant=variant, op_counts={e.key: e.count for e in prof.key_averages()
                                                              if e.key in interesting})))
    if args.timing_pairs:
        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize()
        for variant in ("control", "expanded"):
            sample(variant, False)
        for pair in range(args.timing_pairs):
            for variant in (("control", "expanded") if pair % 2 == 0 else ("expanded", "control")):
                sync()
                began = time.perf_counter()
                sample(variant, False)
                sync()
                print(json.dumps(dict(pair=pair, variant=variant, elapsed_s=time.perf_counter()-began)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--arm", choices=("BF", "B01", "B03", "W4A4"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--slab-control", action="store_true")
    parser.add_argument("--force-length", action="store_true")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--timing-pairs", type=int, default=0)
    main(parser.parse_args())
