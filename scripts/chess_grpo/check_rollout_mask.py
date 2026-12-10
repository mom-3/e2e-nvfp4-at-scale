"""Compare the direct mask and its SDPA result to pinned HF, including padded-query negative zeros."""

import argparse
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import DynamicCache, Qwen3Config, Qwen3Model
from transformers.modeling_attn_mask_utils import AttentionMaskConverter

from llm_tokens.chess.rollout_mask import canonical_padding, install_rollout_mask, padded_mask


@torch.no_grad()
def check(device):
    device = torch.device(device)
    cfg = Qwen3Config(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1, head_dim=16,
        num_attention_heads=4, num_key_value_heads=2, sliding_window=None, use_sliding_window=False,
    )
    cfg._attn_implementation = "sdpa"
    decoder = Qwen3Model(cfg).to(device).eval()
    original = decoder._update_causal_mask
    assert install_rollout_mask(decoder)
    for irregular in ([[0, 0]], [[1, 0, 1]], [[0, 2, 1]]):
        assert canonical_padding(torch.tensor(irregular, device=device), device) is None
    torch.manual_seed(42)
    n_words, n_sdpa = 0, 0
    shapes = [(4, 31, 31), (8, 7, 24), (128, 1, 257), (33, 1, 2048), (1, 1, 17)]
    if device.type == "cuda":
        shapes.extend([(256, 656, 656), (256, 1, 2048)])
    for batch, queries, keys in shapes:
        for padded in (False, True):
            past = keys - queries
            prompt_width = past or keys
            pads = (torch.arange(batch, device=device) * 7 % prompt_width).int()
            if padded:
                pads[-1] = prompt_width - 1
            else:
                pads.zero_()
            mask = (torch.arange(keys, device=device) >= pads[:, None]).long()
            meta = canonical_padding(mask[:, :prompt_width], device)
            assert meta is not None and meta[1] == padded
            positions = torch.empty(queries, 2, device=device, dtype=torch.long)[:, 1]
            positions.copy_(torch.arange(past, keys, device=device))
            hidden = torch.empty(batch, queries, 64, device=device, dtype=torch.bfloat16)
            cache = DynamicCache()
            if past:
                prior = hidden.new_empty(batch, 2, past, 16)
                cache.update(prior, prior, 0)
            baseline = original(mask, hidden, positions, cache, False)
            if device.type == "cuda":
                with patch("llm_tokens.chess.rollout_mask.padded_mask", wraps=padded_mask) as kernel:
                    unmarked = decoder._update_causal_mask(mask, hidden, positions, cache, False)
                    if baseline is None:
                        assert unmarked is None
                    else:
                        assert torch.equal(unmarked.view(torch.int16), baseline.view(torch.int16))
                    assert kernel.call_count == 0
                    cache._chess_left_padding = meta
                    actual = decoder._update_causal_mask(mask, hidden, positions, cache, False)
                    assert kernel.call_count == int(baseline is not None)
            else:
                # The CPU implementation skips HF's CUDA-only all-masked-row transform.
                if baseline is not None:
                    baseline = AttentionMaskConverter._unmask_unattended(baseline, torch.finfo(hidden.dtype).min)
                actual = None if not padded and (queries == 1 or past == 0) else padded_mask(meta[0], positions, keys)
            if baseline is None:
                assert actual is None
                continue
            assert actual.stride() == baseline.stride()
            assert torch.equal(actual.view(torch.int16), baseline.view(torch.int16))
            n_words += actual.numel()
            # Exercise the exact same selected SDPA kernel, including mask layout and dtype.
            q = torch.randn(batch, 2, queries, 32, device=device, dtype=torch.bfloat16)
            k, v = torch.randn(2, batch, 2, keys, 32, device=device, dtype=torch.bfloat16)
            left = F.scaled_dot_product_attention(q, k, v, attn_mask=baseline)
            right = F.scaled_dot_product_attention(q, k, v, attn_mask=actual)
            assert torch.equal(left.view(torch.int16), right.view(torch.int16))
            n_sdpa += 1
    print(f"ROLLOUT_MASK_PASS device={device} words={n_words} sdpa_pairs={n_sdpa}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    check(args.device)
