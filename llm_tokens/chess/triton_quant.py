"""Bit-exact fused Triton kernels for E4M3 and NVFP4 activation quantization.

Uses IEEE-754 round-to-nearest-even division (tl.div_rn) and rint (libdevice.rint)
to match ATen's quantize_eager bit-for-bit in a single GPU kernel launch.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


_FLT_MIN = float(torch.finfo(torch.float32).tiny)


@triton.jit
def _e4m3_round(x):
    """Bit-exact E4M3 rounding matching projection_precision.e4mx(x, 3)."""
    max_val = 448.0
    min_step = 0.001953125  # 2 ** -9
    min_exp_val = 0.015625  # 2 ** -6
    mag = tl.minimum(tl.abs(x), max_val)
    exponent = tl.floor(libdevice.log2(tl.maximum(mag, min_exp_val)))
    step = tl.maximum(libdevice.exp2(exponent - 3.0), min_step)
    q = tl.minimum(libdevice.rint(tl.div_rn(mag, step)) * step, max_val)
    signed = libdevice.copysign(q, x)
    return tl.where(x == 0.0, x, signed)


@triton.jit
def _e4m3_act_kernel(
    x_ptr,
    out_ptr,
    M,
    K,
    stride_xm,
    stride_om,
    num_blocks_k,
    FLT_MIN: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // num_blocks_k
    blk = pid % num_blocks_k
    offs = blk * 128 + tl.arange(0, 128)
    mask = offs < K
    x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    flt_min = tl.full((), FLT_MIN, tl.float32)
    inv_448 = tl.div_rn(tl.full((), 1.0, tl.float32), tl.full((), 448.0, tl.float32))
    scale = tl.maximum(amax * inv_448, flt_min)
    scaled = tl.div_rn(x, scale)
    decoded = _e4m3_round(scaled) * scale
    tl.store(out_ptr + row * stride_om + offs, decoded.to(tl.bfloat16), mask=mask)


@triton.jit
def _nvfp4_act_kernel(
    x_ptr,
    out_ptr,
    K,
    stride_xm,
    stride_om,
    NUM_BLOCKS: tl.constexpr,
    FLT_MIN: tl.constexpr,
):
    row = tl.program_id(0)
    b_offs = tl.arange(0, NUM_BLOCKS)
    e_offs = tl.arange(0, 16)
    col_offs = b_offs[:, None] * 16 + e_offs[None, :]
    mask = col_offs < K
    x = tl.load(x_ptr + row * stride_xm + col_offs, mask=mask, other=0.0).to(tl.float32)

    # Per-token outer scale (over all K elements)
    row_amax = tl.max(tl.max(tl.abs(x), axis=1), axis=0)
    flt_min = tl.full((), FLT_MIN, tl.float32)
    inv_2688 = tl.div_rn(tl.full((), 1.0, tl.float32), tl.full((), 2688.0, tl.float32))
    outer = tl.maximum(row_amax * inv_2688, flt_min)
    target = tl.div_rn(x, outer)

    # Per-16-element block scale in E4M3
    blk_amax = tl.max(tl.abs(target), axis=1)
    inv_6 = tl.div_rn(tl.full((), 1.0, tl.float32), tl.full((), 6.0, tl.float32))
    blk_scale_in = blk_amax * inv_6
    blk_scale = _e4m3_round(blk_scale_in)[:, None]
    denom = tl.where(blk_scale == 0.0, 1.0, blk_scale)
    norm = tl.div_rn(target, denom)
    mag = tl.abs(norm)

    # Finite E2M1 codebook rounding (even code indices own ties)
    rounded = tl.where(mag > 0.25, 0.5, 0.0)
    rounded = tl.where(mag >= 0.75, 1.0, rounded)
    rounded = tl.where(mag > 1.25, 1.5, rounded)
    rounded = tl.where(mag >= 1.75, 2.0, rounded)
    rounded = tl.where(mag > 2.5, 3.0, rounded)
    rounded = tl.where(mag >= 3.5, 4.0, rounded)
    rounded = tl.where(mag > 5.0, 6.0, rounded)

    signed = libdevice.copysign(rounded, norm)
    signed = tl.where(norm == 0.0, norm, signed)
    decoded = (signed * blk_scale) * outer
    tl.store(out_ptr + row * stride_om + col_offs, decoded.to(tl.bfloat16), mask=mask)


def quantize_activation_triton(value: torch.Tensor, mode: str) -> torch.Tensor:
    """Fused single-kernel activation quantization for CUDA tensors."""
    orig_shape = value.shape
    tokens = value.reshape(-1, orig_shape[-1]).contiguous()
    M, K = tokens.shape
    out = torch.empty((M, K), device=tokens.device, dtype=torch.bfloat16)
    if M == 0:
        return out.reshape(orig_shape)

    if mode == "e4m3":
        num_blocks_k = triton.cdiv(K, 128)
        grid = (M * num_blocks_k,)
        _e4m3_act_kernel[grid](
            tokens,
            out,
            M,
            K,
            tokens.stride(0),
            out.stride(0),
            num_blocks_k,
            FLT_MIN=_FLT_MIN,
            num_warps=4,
        )
        return out.reshape(orig_shape)

    if mode == "nvfp4":
        if K % 16 != 0:
            raise ValueError("NVFP4 projection K must be divisible by 16")
        num_blocks = triton.next_power_of_2(K // 16)
        grid = (M,)
        _nvfp4_act_kernel[grid](
            tokens,
            out,
            K,
            tokens.stride(0),
            out.stride(0),
            NUM_BLOCKS=num_blocks,
            FLT_MIN=_FLT_MIN,
            num_warps=4 if num_blocks <= 64 else 8,
        )
        return out.reshape(orig_shape)

    raise ValueError(f"Unsupported Triton activation quantization mode: {mode}")


@torch.library.custom_op("chess_precision::quantize_activation_triton", mutates_args=(), device_types="cuda")
def quantize_activation_triton_op(value: torch.Tensor, mode: str) -> torch.Tensor:
    return quantize_activation_triton(value, mode)


@quantize_activation_triton_op.register_fake
def _quantize_activation_triton_fake(value: torch.Tensor, mode: str) -> torch.Tensor:
    return torch.empty_like(value, dtype=torch.bfloat16)
