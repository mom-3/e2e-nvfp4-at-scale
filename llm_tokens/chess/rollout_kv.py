"""One-launch, bit-preserving append into the owned W4A4 decode cache."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["column"], do_not_specialize_on_alignment=["column"])
def _append_one(keys, values, slab, column, capacity, batch_heads, k_batch, k_head,
                v_batch, v_head, HEADS: tl.constexpr, WIDTH: tl.constexpr):
    bh = tl.program_id(0)
    b, h = (bh // HEADS).to(tl.int64), (bh % HEADS).to(tl.int64)
    d = tl.arange(0, WIDTH)
    # Keep every BF16 word, including NaN payloads and signed zero.
    src_k = keys.to(tl.pointer_type(tl.uint16)) + b * k_batch + h * k_head + d
    src_v = values.to(tl.pointer_type(tl.uint16)) + b * v_batch + h * v_head + d
    dst_k = slab.to(tl.pointer_type(tl.uint16)) + (bh * capacity + column) * WIDTH + d
    dst_v = dst_k + batch_heads * capacity * WIDTH
    tl.store(dst_k, tl.load(src_k))
    tl.store(dst_v, tl.load(src_v))


def append_one_if_supported(k, v, slab, column):
    # Called only for a one-column append on the private contiguous [2,B,H,C,D] slab.
    if not (k.is_cuda and k.device == v.device == slab.device and k.dtype == v.dtype == slab.dtype == torch.bfloat16
            and k.shape == v.shape and k.shape[1:] == (4, 1, 128) and k.stride(-1) == v.stride(-1) == 1
            and slab.numel() <= 2**31 - 1):
        return False
    batch_heads = k.size(0) * 4
    _append_one[(batch_heads,)](
        k, v, slab, column, slab.size(-2), batch_heads, k.stride(0), k.stride(1),
        v.stride(0), v.stride(1), HEADS=4, WIDTH=128, num_warps=4,
    )
    return True
