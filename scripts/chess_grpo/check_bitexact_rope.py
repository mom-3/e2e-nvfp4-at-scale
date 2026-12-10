"""Compare the paired SM80 rotary kernel with the pinned HF BF16 reference."""

import argparse
import json
import os
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, GenerationConfig
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from llm_tokens.chess import triton_rope
from llm_tokens.chess.projection_precision import prepare_training_model


def check_tensor(result, reference):
    assert (result.shape, result.dtype, result.stride()) == (reference.shape, reference.dtype, reference.stride())
    got = result.contiguous().reshape(-1).view(torch.uint8)
    expected = reference.contiguous().reshape(-1).view(torch.uint8)
    if not torch.equal(got, expected):
        i = int((got != expected).nonzero()[0].item())
        raise AssertionError(f"First divergent byte {i}, {got[i].item()} vs {expected[i].item()}")


def check_primitives():
    words = 0
    for batch, length in ((1, 1), (7, 1), (128, 1), (256, 1), (1, 311), (4, 656)):
        opts = dict(device="cuda", dtype=torch.bfloat16)
        q = torch.randn(batch, length, 8, 128, **opts).transpose(1, 2)
        k = torch.randn(batch, length, 4, 128, **opts).transpose(1, 2)
        cos = torch.randn(batch, length, 128, **opts)
        sin = torch.randn_like(cos)
        for x in (q, k, cos, sin):
            x[..., ::31] = 0.
            x[..., 1::31] = -0.
        for x in (q, k):
            x[..., 2] = 2.**-133
            x[..., 3] = -2.**-133
            x[..., 65] = 2.**-126
        assert triton_rope.supports_paired_rotary(q, k, cos, sin)
        assert not triton_rope.supports_paired_rotary(q[..., ::2], k, cos, sin)
        for actual, expected in zip(triton_rope.paired_rotary(q, k, cos, sin),
                                    apply_rotary_pos_emb(q, k, cos, sin), strict=True):
            check_tensor(actual, expected)
            words += actual.numel()
    return words


def check_checkpoint(path):
    # Same clean weights and RNG for both runs. Require actual dispatch during
    # prefill AND decode. A shared fallback must never qualify as parity.
    ids = torch.tensor([[5, 10, 9, 20, 15, 39, 44, 60], [0, 0, 0, 12, 15, 16, 55, 41],
                        [0, 0, 0, 0, 9, 24, 29, 67], [6, 29, 31, 22, 51, 49, 36, 12]], device="cuda")
    original_rotate = triton_rope.paired_rotary
    positions = []

    def verified(q, k, cos, sin):
        result = original_rotate(q, k, cos, sin)
        for actual, reference in zip(result, apply_rotary_pos_emb(q, k, cos, sin), strict=True):
            check_tensor(actual, reference)
        positions.append(q.shape[2])
        return result

    trajectories = []
    for enabled in (False, True):
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation="sdpa")
        with patch.dict(os.environ, CHESS_BITEXACT_ROPE=str(int(enabled))):
            prepare_training_model(model, "nvfp4", "adamw", backward_mode="bf16")
        model.cuda().eval()
        raw_logits = []
        handle = model.lm_head.register_forward_hook(lambda _, args, out: raw_logits.append(out.detach().cpu()))
        try:
            with torch.random.fork_rng(devices=[0]), patch.object(triton_rope, "paired_rotary", verified):
                torch.manual_seed(42)
                gen = GenerationConfig(do_sample=True, top_k=0, top_p=1., pad_token_id=0, eos_token_id=[1, 84])
                result = model.generate(input_ids=ids, attention_mask=(ids != 0).long(), generation_config=gen,
                                        max_new_tokens=12, output_scores=True, return_dict_in_generate=True)
                trajectories.append((torch.stack(raw_logits), torch.stack(result.scores).cpu(),
                                     result.sequences.cpu(), torch.cuda.get_rng_state()))
                draws = len(result.scores)
                assert len(positions) == (model.config.num_hidden_layers * draws if enabled else 0)
        finally:
            handle.remove()
        del model, result
    for actual, expected in zip(*trajectories, strict=True):
        check_tensor(actual, expected)
    assert {1, ids.shape[1]} == set(positions)
    return dict(layer_calls=len(positions), draws=draws, raw_logit_values=trajectories[0][0].numel())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Clean 50M NVFP4 SFT export")
    args = parser.parse_args()
    torch.manual_seed(42)
    print(json.dumps(dict(device=torch.cuda.get_device_name(), primitive_bf16_words=check_primitives(),
                          checkpoint=check_checkpoint(args.model), mismatches=0)))


if __name__ == "__main__":
    main()
