"""CHESS_BITEXACT_ROPE kernel for the dense, head-last Qwen3 50M inference layout."""

import torch
import triton
import triton.language as tl


@triton.jit
def _round_bf16(value):
    bits = value.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    # Match the SM80 BF16 conversion of NaNs as well as finite RN-even.
    word = tl.where(value != value, 0x7fff, rounded).to(tl.uint16)
    return word.to(tl.bfloat16, bitcast=True)


@triton.jit
def _paired_rotary_kernel(query, key, cos, sin, query_out, key_out):
    token = tl.program_id(0) // 12
    head = tl.program_id(0) % 12
    if head < 8:
        source = query
        target = query_out
        row = token * 8 + head
    else:
        source = key
        target = key_out
        row = token * 4 + head - 8
    lane = tl.arange(0, 128)
    x = tl.load(source + row * 128 + lane).to(tl.float32)
    other = tl.load(source + row * 128 + (lane ^ 64)).to(tl.float32)
    rotated = tl.where(lane < 64, -other, other)
    c = tl.load(cos + token * 128 + lane).to(tl.float32)
    s = tl.load(sin + token * 128 + lane).to(tl.float32)
    # The original two eager BF16 multiplications each round before the add.
    first = _round_bf16(x * c).to(tl.float32)
    second = _round_bf16(rotated * s).to(tl.float32)
    tl.store(target + row * 128 + lane, _round_bf16(first + second))


def supports_paired_rotary(query, key, cos, sin):
    if query.ndim != 4:
        return False
    batch, heads, length, dim = query.shape
    if not (batch and length and heads == 8 and dim == 128 and key.shape == (batch, 4, length, dim)):
        return False
    if batch * length * heads * dim > 2**31:
        return False  # The kernel uses signed 32-bit element offsets.
    if cos.shape != (batch, length, dim) or sin.shape != cos.shape:
        return False
    if not (query.is_cuda and all(t.device == query.device and t.dtype == torch.bfloat16
                                  for t in (query, key, cos, sin))):
        return False
    # q_norm/k_norm produced [B, T, H, D] and the caller transposed T and H.
    return (query.stride() == (length * 1024, 128, 1024, 1)
            and key.stride() == (length * 512, 128, 512, 1)
            and cos.is_contiguous() and sin.is_contiguous())


def paired_rotary(query, key, cos, sin):
    """Caller must check supports_paired_rotary before using this layout."""
    batch, _, length, _ = query.shape
    if length == 1:
        # TensorIterator canonicalizes the singleton query stride to D.
        q_out = query.new_empty(query.shape)
        k_out = key.new_empty(key.shape)
    else:
        q_out = torch.empty_like(query)
        k_out = torch.empty_like(key)
    _paired_rotary_kernel[(batch * length * 12,)](
        query, key, cos, sin, q_out, k_out, num_warps=4, enable_fp_fusion=False)
    return q_out, k_out
