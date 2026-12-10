"""Check ownership, growth, per-turn reset and exact HF rollout output on CPU or CUDA."""

import argparse
import os
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, DynamicCache, Qwen3Config, Qwen3ForCausalLM

from llm_tokens.chess.projection_precision import prepare_training_model
from verl import DataProto
from verl.workers.rollout.hf_rollout import CUDATurnRollout, _TurnDynamicCache


def bits(tensor):
    return tensor.detach().contiguous().view(torch.uint8).cpu()


def check_fused_copy(device):
    from llm_tokens.chess.rollout_kv import append_one_if_supported

    # All 65,536 BF16 bit patterns. V is a noncontiguous slice of packed QKV.
    words = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
    keys = words.view(torch.bfloat16).view(128, 4, 1, 128)
    packed = torch.empty(128, 2048, device=device, dtype=torch.bfloat16)
    values = packed[:, 1536:].view_as(keys)
    values.view(torch.int16).copy_(keys.view(torch.int16).flip([1]))
    slab = keys.new_full((2, 128, 4, 3, 128), -0.0)
    expected = slab.clone()
    expected[0, ..., 1:2, :].copy_(keys)
    expected[1, ..., 1:2, :].copy_(values)
    assert append_one_if_supported(keys, values, slab, 1)
    assert torch.equal(slab.view(torch.int16), expected.view(torch.int16))
    bad_stride = keys.new_empty(128, 4, 1, 256)[..., ::2]
    assert not append_one_if_supported(bad_stride, values, slab, 0)
    assert not append_one_if_supported(keys.float(), values, slab, 0)
    assert torch.equal(slab.view(torch.int16), expected.view(torch.int16))


def check_storage(device):
    reference = DynamicCache()
    cache = _TurnDynamicCache(263)
    # Full initial prompt, fills it to the first boundary, grows twice, reaches the cap.
    for n in (3, 128, 1, 128, 3):
        for layer in range(2):
            packed = torch.randn((2, n, 16 * 4), device=device, dtype=torch.bfloat16)
            k, v = (view.reshape(2, n, 2, 8).transpose(1, 2) for view in packed.split(16, dim=-1)[2:])
            returned = cache.update(k, v, layer)
            expected = reference.update(k, v, layer)
            for actual, target in zip(returned, expected):
                assert torch.equal(bits(actual), bits(target))
            assert cache.get_seq_length(layer) == reference.get_seq_length(layer)
            assert cache._seen_tokens == reference._seen_tokens
            assert cache._slabs[layer].size(-2) <= cache.limit
            if n == 3 and cache.get_seq_length(layer) == 3:
                assert cache._slabs[layer].size(-2) == 131
                assert returned[1].stride() == v.stride()
                assert cache.value_cache[layer].untyped_storage().data_ptr() != v.untyped_storage().data_ptr()
    assert cache.get_max_cache_shape() is None and cache.get_seq_length() == cache.limit
    try:
        cache.update(k[..., :1, :], v[..., :1, :], 0)
    except ValueError:
        pass
    else:
        raise AssertionError("Cache accepted an overflowing token")


@torch.no_grad()
def check_rollout(model, device, include_mask):
    cfg = OmegaConf.create({"temperature": 0.83, "val_kwargs": {"temperature": 1.0}, "max_model_len": 64})
    ids = torch.tensor([[0, 0, 12, 31], [8, 12, 57, 10], [0, 71, 32, 24]], device=device)
    prompts = DataProto.from_dict({"input_ids": ids, "attention_mask": ids.ne(0).long()})
    prompts.meta_info.update(eos_token_id=1, pad_token_id=0, collect_full_log_probs=True)

    def draw(kv, score_free, mask):
        flags = {"CHESS_BITEXACT_KV": str(int(kv)), "CHESS_BITEXACT_EVAL_RETURN": str(int(score_free)),
                 "CHESS_BITEXACT_MASK": str(int(mask))}
        with patch.dict(os.environ, flags):
            sampler = CUDATurnRollout(model, cfg)
        assert (sampler._turn_kv, sampler._score_free_return, sampler._turn_mask) == (kv, score_free, mask)
        generate = model.generate
        trace = []
        storage_on_entry = []
        fused_appends = []

        def record(*args, **kwargs):
            cache = kwargs.get("past_key_values")
            if kv:
                assert isinstance(cache, _TurnDynamicCache) and cache.get_seq_length() == 0
                storage_on_entry.append(cache.get_seq_length())
                if sampler._fused_kv_copy:
                    copy = cache._append_one

                    def traced_append(*args):
                        applied = copy(*args)
                        fused_appends.append(applied)
                        return applied

                    cache._append_one = traced_append
            if mask:
                assert cache._chess_left_padding[1] and cache.get_seq_length() == 0
            out = generate(*args, **kwargs)
            if kwargs["output_scores"]:
                trace.extend(bits(score) for score in out.scores)
            if score_free and not kwargs["output_scores"]:
                assert torch.is_tensor(out)
            return out

        with patch.object(model, "generate", record):
            for validation in (False, True, False):
                prompts.meta_info["validate"] = validation
                data = sampler.generate_sequences(prompts, stop_token_ids=[84], max_tokens=8, n=1)
                trace.extend(bits(data.batch[key]) for key in sorted(data.batch.keys()))
                trace.append(bits(sampler.generator.get_state()))
        if kv:
            assert storage_on_entry == [0, 0, 0]
            if sampler._fused_kv_copy and model.config.num_key_value_heads == 4 and model.config.head_dim == 128:
                assert fused_appends and all(fused_appends)
        return trace

    before = draw(False, False, False)
    variants = [(True, True, False)]
    if include_mask:
        variants.extend([(False, False, True), (True, True, True)])
    for variant in variants:
        after = draw(*variant)
        assert len(before) == len(after) and all(torch.equal(a, b) for a, b in zip(before, after)), variant
    with patch.dict(os.environ, {"CHESS_BITEXACT_KV": "1"}):
        with patch.object(model.model.layers[0].self_attn, "_chess_attention_options", object(), create=True):
            assert not CUDATurnRollout(model, cfg)._turn_kv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Local clean SFT directory. Defaults to a small Qwen3 fixture.")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--include-mask", action="store_true", help="Also replay direct CUDA mask alone and with KV.")
    args = parser.parse_args()
    if args.include_mask and args.device != "cuda":
        parser.error("--include-mask requires the CUDA attention path")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    check_storage(args.device)
    if args.device == "cuda":
        check_fused_copy(args.device)
    if args.model:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float32, attn_implementation="sdpa", local_files_only=True,
        )
    else:
        config = Qwen3Config(
            vocab_size=85, hidden_size=64, intermediate_size=128, head_dim=16,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            use_sliding_window=False, sliding_window=None,
        )
        config._attn_implementation = "sdpa"
        model = Qwen3ForCausalLM(config)
    prepare_training_model(model, "nvfp4", "adamw", backward_mode="bf16")
    check_rollout(model.to(args.device).eval(), args.device, args.include_mask)
    print(f"TURN_CACHE_PASS device={args.device} model={args.model or 'fixture'}", flush=True)
