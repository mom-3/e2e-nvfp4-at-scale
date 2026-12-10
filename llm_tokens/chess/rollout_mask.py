"""Direct BF16 mask for the pinned eager Qwen3 CUDA chess sampler."""

from types import MethodType

import torch
import triton
import triton.language as tl
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model


@triton.jit
def _left_pad_mask(pads, positions, out_words, queries, keys, pos_stride, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = idx < queries * keys
    pad = tl.load(pads + row)
    query = tl.load(positions + (idx // keys) * pos_stride, mask=in_bounds, other=0)
    key = idx % keys
    # Pinned CUDA SDPA unmasks an entire row when the query is in the left pad.
    allowed = (query < pad) | ((pad <= key) & (key <= query))
    # Exact BF16 bit patterns of -0.0 and torch.finfo(bfloat16).min.
    bits = tl.where(allowed, -32768, -129).to(tl.int16)
    tl.store(out_words + row.to(tl.int64) * queries * keys + idx, bits, mask=in_bounds)


def padded_mask(pads, positions, keys):
    queries = positions.numel()
    out = torch.empty((pads.numel(), 1, queries, keys), dtype=torch.bfloat16, device=pads.device)
    grid = (triton.cdiv(queries * keys, 256), pads.numel())
    _left_pad_mask[grid](pads, positions, out.view(torch.int16), queries, keys, positions.stride(0), BLOCK=256)
    return out


def canonical_padding(mask, device):
    """Verify each nonempty 0*1+ row once, before HF starts appending a column of ones per sample."""
    if mask.ndim != 2 or mask.numel() == 0:
        return None
    width = mask.size(1)
    pads = (mask == 0).sum(dim=1, dtype=torch.int32)
    expected = torch.arange(width, device=mask.device) >= pads[:, None]
    valid, padded = torch.stack(((mask.eq(expected).all() & (pads < width).all()), (pads != 0).any())).tolist()
    if valid:
        return pads.to(device=device), padded
    return None


def _update_rollout_mask(self, attention_mask, input_tensor, cache_position, past_key_values, output_attentions=False):
    metadata = getattr(past_key_values, "_chess_left_padding", None)
    if (metadata is not None and input_tensor.is_cuda and input_tensor.dtype == torch.bfloat16
            and not self.training and not torch.is_grad_enabled() and not output_attentions
            and not torch.compiler.is_compiling() and attention_mask is not None and attention_mask.ndim == 2):
        pads, padded = metadata
        batch, queries = input_tensor.shape[:2]
        keys = attention_mask.size(-1)
        past = past_key_values.get_seq_length()
        if (batch == pads.numel() and cache_position.ndim == 1 and cache_position.numel() == queries
                and keys == queries + past):
            if not padded and (queries == 1 or past == 0):
                return None
            return padded_mask(pads, cache_position, keys)
    return Qwen3Model._update_causal_mask(self, attention_mask, input_tensor, cache_position,
                                         past_key_values, output_attentions)


def install_rollout_mask(decoder):
    """Unmarked caches (including the learner and reference) always use the original method."""
    method = getattr(decoder._update_causal_mask, "__func__", None)
    if method not in (Qwen3Model._update_causal_mask, _update_rollout_mask):
        return False
    decoder._update_causal_mask = MethodType(_update_rollout_mask, decoder)
    return True
