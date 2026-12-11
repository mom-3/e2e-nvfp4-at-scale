"""Bit-exact fused Triton kernels for E4M3 and NVFP4 activation quantization.

Uses IEEE-754 round-to-nearest-even division (tl.div_rn) and rint (libdevice.rint)
to match ATen's quantize_eager bit-for-bit in a single GPU kernel launch.
"""

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


_FLT_MIN = float(torch.finfo(torch.float32).tiny)
_SCALE_EXPONENT_BITS = os.environ.get("CHESS_BITEXACT_E4M3") == "1"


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
def _nvfp4_block_scale(x, EXPONENT_BITS: tl.constexpr):
    # x is the nonnegative per-block amax scaled by 1/6. Generic signed E4M3
    # activations continue to use _e4m3_round.
    if EXPONENT_BITS:
        mag = tl.minimum(x, 448.0)
        biased_exponent = mag.to(tl.int32, bitcast=True) >> 23
        # E4M3's minimum step is 2**-9, biased exponent 118.
        step = (tl.maximum(biased_exponent - 3, 118) << 23).to(tl.float32, bitcast=True)
        return tl.minimum(libdevice.rint(tl.div_rn(mag, step)) * step, 448.0)
    else:
        return _e4m3_round(x)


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
def _decode_nvfp4(target, blk_scale, outer):
    denom = tl.where(blk_scale == 0.0, 1.0, blk_scale)
    norm = tl.div_rn(target, denom)
    mag = tl.abs(norm)

    rounded = tl.where(mag > 0.25, 0.5, 0.0)
    rounded = tl.where(mag >= 0.75, 1.0, rounded)
    rounded = tl.where(mag > 1.25, 1.5, rounded)
    rounded = tl.where(mag >= 1.75, 2.0, rounded)
    rounded = tl.where(mag > 2.5, 3.0, rounded)
    rounded = tl.where(mag >= 3.5, 4.0, rounded)
    rounded = tl.where(mag > 5.0, 6.0, rounded)

    signed = libdevice.copysign(rounded, norm)
    signed = tl.where(norm == 0.0, norm, signed)
    return (signed * blk_scale) * outer


@triton.jit
def _nvfp4_quant_tile(x_f32, FLT_MIN: tl.constexpr, EXPONENT_BITS: tl.constexpr, FOUR_OVER_SIX: tl.constexpr):
    """One quantizer for direct projection inputs, RMSNorm and SwiGLU."""
    row_amax = tl.max(tl.max(tl.abs(x_f32), axis=1), axis=0)
    flt_min = tl.full((), FLT_MIN, tl.float32)
    inv_2688 = tl.div_rn(tl.full((), 1.0, tl.float32), tl.full((), 2688.0, tl.float32))
    outer = tl.maximum(row_amax * inv_2688, flt_min)
    target = tl.div_rn(x_f32, outer)
    blk_amax = tl.max(tl.abs(target), axis=1)
    inv_6 = tl.div_rn(tl.full((), 1.0, tl.float32), tl.full((), 6.0, tl.float32))
    scale6 = _nvfp4_block_scale(blk_amax * inv_6, EXPONENT_BITS)[:, None]
    decoded = _decode_nvfp4(target, scale6, outer)
    if FOUR_OVER_SIX:
        scale4 = _nvfp4_block_scale(blk_amax * 0.25, EXPONENT_BITS)[:, None]
        candidate = _decode_nvfp4(target, scale4, outer)
        # A fused multiply-subtract could score an unrounded reconstruction.
        # Sum the 16 FP32 error magnitudes in FP64 to avoid layout-sensitive ties.
        err4 = tl.sum(tl.abs(libdevice.sub_rn(x_f32, candidate)).to(tl.float64), axis=1)
        err6 = tl.sum(tl.abs(libdevice.sub_rn(x_f32, decoded)).to(tl.float64), axis=1)
        decoded = tl.where((err4 < err6)[:, None], candidate, decoded)
    return decoded.to(tl.bfloat16)


@triton.jit
def _nvfp4_act_kernel(
    x_ptr,
    out_ptr,
    K,
    stride_xm,
    stride_om,
    NUM_BLOCKS: tl.constexpr,
    FLT_MIN: tl.constexpr,
    EXPONENT_BITS: tl.constexpr,
    FOUR_OVER_SIX: tl.constexpr,
):
    row = tl.program_id(0)
    b_offs = tl.arange(0, NUM_BLOCKS)
    e_offs = tl.arange(0, 16)
    col_offs = b_offs[:, None] * 16 + e_offs[None, :]
    mask = col_offs < K
    x = tl.load(x_ptr + row * stride_xm + col_offs, mask=mask, other=0.0).to(tl.float32)

    decoded = _nvfp4_quant_tile(x, FLT_MIN, EXPONENT_BITS, FOUR_OVER_SIX)
    tl.store(out_ptr + row * stride_om + col_offs, decoded.to(tl.bfloat16), mask=mask)


def _token_rows(value):
    """K is contiguous in the kernel. Split projections may have gaps between rows."""
    rows = value.reshape(-1, value.shape[-1])
    return rows if rows.stride(-1) == 1 else rows.contiguous()


def quantize_activation_triton(value: torch.Tensor, mode: str) -> torch.Tensor:
    """Fused single-kernel activation quantization for CUDA tensors."""
    orig_shape = value.shape
    tokens = _token_rows(value)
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

    if mode in ("nvfp4", "nvfp4_act_4over6"):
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
            EXPONENT_BITS=_SCALE_EXPONENT_BITS,
            FOUR_OVER_SIX=mode == "nvfp4_act_4over6",
            num_warps=4 if num_blocks <= 64 else 8,
        )
        return out.reshape(orig_shape)

    raise ValueError(f"Unsupported Triton activation quantization mode: {mode}")


@torch.library.custom_op("chess_precision::quantize_activation_triton", mutates_args=(), device_types="cuda")
def quantize_activation_triton_op(value: torch.Tensor, mode: str) -> torch.Tensor:
    return quantize_activation_triton(value, mode)


@quantize_activation_triton_op.register_fake
def _quantize_activation_triton_fake(value: torch.Tensor, mode: str) -> torch.Tensor:
    return value.new_empty(value.shape, dtype=torch.bfloat16)


@triton.jit
def _swiglu_nvfp4_kernel(
    gate_ptr,
    up_ptr,
    act_out_ptr,
    q_out_ptr,
    K,
    stride_gm,
    stride_um,
    stride_am,
    stride_qm,
    NUM_BLOCKS: tl.constexpr,
    FLT_MIN: tl.constexpr,
    EXPONENT_BITS: tl.constexpr,
    FOUR_OVER_SIX: tl.constexpr,
    EMIT_ACT: tl.constexpr,
):
    """Fused SwiGLU (silu(gate) * up) + bit-exact NVFP4 quantization in one pass."""
    row = tl.program_id(0)
    b_offs = tl.arange(0, NUM_BLOCKS)
    e_offs = tl.arange(0, 16)
    col_offs = b_offs[:, None] * 16 + e_offs[None, :]
    mask = col_offs < K

    g = tl.load(gate_ptr + row * stride_gm + col_offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + row * stride_um + col_offs, mask=mask, other=0.0).to(tl.float32)

    # silu(g) * u in FP32, cast to BF16 to match eager SwiGLU output dtype
    silu_g = g * tl.sigmoid(g)
    act_bf16 = (silu_g * u).to(tl.bfloat16)
    if EMIT_ACT:
        tl.store(act_out_ptr + row * stride_am + col_offs, act_bf16, mask=mask)

    # Quantize the exact BF16 activation in-register (zero extra HBM read)
    q_bf16 = _nvfp4_quant_tile(act_bf16.to(tl.float32), FLT_MIN, EXPONENT_BITS, FOUR_OVER_SIX)
    tl.store(q_out_ptr + row * stride_qm + col_offs, q_bf16, mask=mask)


@triton.jit
def _rmsnorm_nvfp4_kernel(
    x_ptr,
    w_ptr,
    y_out_ptr,
    q_out_ptr,
    K,
    eps,
    stride_xm,
    stride_ym,
    stride_qm,
    NUM_BLOCKS: tl.constexpr,
    FLT_MIN: tl.constexpr,
    EXPONENT_BITS: tl.constexpr,
    FOUR_OVER_SIX: tl.constexpr,
):
    """Fused Qwen3 RMSNorm + bit-exact NVFP4 quantization in one pass."""
    row = tl.program_id(0)
    b_offs = tl.arange(0, NUM_BLOCKS)
    e_offs = tl.arange(0, 16)
    col_offs = b_offs[:, None] * 16 + e_offs[None, :]
    mask = col_offs < K

    x = tl.load(x_ptr + row * stride_xm + col_offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + col_offs, mask=mask, other=0.0).to(tl.float32)

    # Per-token RMSNorm in FP32 matching Qwen3RMSNorm
    sq_sum = tl.sum(tl.sum(x * x, axis=1), axis=0)
    inv_rms = libdevice.rsqrt(sq_sum / K + eps)
    y_bf16 = (x * inv_rms * w).to(tl.bfloat16)
    tl.store(y_out_ptr + row * stride_ym + col_offs, y_bf16, mask=mask)

    # Quantize the exact BF16 normalized output in-register (zero extra HBM read)
    q_bf16 = _nvfp4_quant_tile(y_bf16.to(tl.float32), FLT_MIN, EXPONENT_BITS, FOUR_OVER_SIX)
    tl.store(q_out_ptr + row * stride_qm + col_offs, q_bf16, mask=mask)


def swiglu_nvfp4_triton(gate: torch.Tensor, up: torch.Tensor, *, emit_act: bool = True, four_over_six: bool = False):
    """Quantize the rounded BF16 SwiGLU result, optionally returning its raw value."""
    orig_shape = gate.shape
    g = _token_rows(gate)
    u = _token_rows(up)
    M, K = g.shape
    if K % 16 != 0:
        raise ValueError("NVFP4 projection K must be divisible by 16")
    act_out = torch.empty((M, K), device=g.device, dtype=torch.bfloat16) if emit_act else None
    q_out = torch.empty((M, K), device=g.device, dtype=torch.bfloat16)
    if M:
        num_blocks = triton.next_power_of_2(K // 16)
        # EMIT_ACT=False compiles away all references to the raw output pointer.
        _swiglu_nvfp4_kernel[(M,)](
            g, u, act_out if emit_act else q_out, q_out, K,
            g.stride(0), u.stride(0), K, K,
            NUM_BLOCKS=num_blocks, FLT_MIN=_FLT_MIN, EXPONENT_BITS=_SCALE_EXPONENT_BITS,
            FOUR_OVER_SIX=four_over_six, EMIT_ACT=emit_act, num_warps=4 if num_blocks <= 64 else 8,
        )
    q_out = q_out.reshape(orig_shape)
    return (act_out.reshape(orig_shape), q_out) if emit_act else q_out


def rmsnorm_nvfp4_triton(x: torch.Tensor, weight: torch.Tensor, eps: float, four_over_six: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + NVFP4 quantization returning (y_bf16, q_y_bf16)."""
    orig_shape = x.shape
    x_2d = _token_rows(x)
    w = weight.contiguous()
    M, K = x_2d.shape
    if K % 16 != 0:
        raise ValueError("NVFP4 projection K must be divisible by 16")
    y_out = torch.empty((M, K), device=x_2d.device, dtype=torch.bfloat16)
    q_out = torch.empty((M, K), device=x_2d.device, dtype=torch.bfloat16)
    if M == 0:
        return y_out.reshape(orig_shape), q_out.reshape(orig_shape)
    num_blocks = triton.next_power_of_2(K // 16)
    _rmsnorm_nvfp4_kernel[(M,)](
        x_2d, w, y_out, q_out, K, float(eps),
        x_2d.stride(0), y_out.stride(0), q_out.stride(0),
        NUM_BLOCKS=num_blocks, FLT_MIN=_FLT_MIN,
        EXPONENT_BITS=_SCALE_EXPONENT_BITS, FOUR_OVER_SIX=four_over_six,
        num_warps=4 if num_blocks <= 64 else 8,
    )
    return y_out.reshape(orig_shape), q_out.reshape(orig_shape)


@torch.library.custom_op("chess_precision::swiglu_nvfp4_triton", mutates_args=(), device_types="cuda")
def swiglu_nvfp4_triton_op(gate: torch.Tensor, up: torch.Tensor, four_over_six: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    return swiglu_nvfp4_triton(gate, up, four_over_six=four_over_six)


@swiglu_nvfp4_triton_op.register_fake
def _swiglu_nvfp4_triton_fake(gate: torch.Tensor, up: torch.Tensor, four_over_six: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    return gate.new_empty(gate.shape, dtype=torch.bfloat16), gate.new_empty(gate.shape, dtype=torch.bfloat16)


@torch.library.custom_op("chess_precision::swiglu_nvfp4_quantized", mutates_args=(), device_types="cuda")
def swiglu_nvfp4_quantized_op(gate: torch.Tensor, up: torch.Tensor, four_over_six: bool = False) -> torch.Tensor:
    return swiglu_nvfp4_triton(gate, up, emit_act=False, four_over_six=four_over_six)


@swiglu_nvfp4_quantized_op.register_fake
def _swiglu_nvfp4_quantized_fake(gate: torch.Tensor, up: torch.Tensor, four_over_six: bool = False) -> torch.Tensor:
    return gate.new_empty(gate.shape, dtype=torch.bfloat16)


@torch.library.custom_op("chess_precision::rmsnorm_nvfp4_triton", mutates_args=(), device_types="cuda")
def rmsnorm_nvfp4_triton_op(x: torch.Tensor, weight: torch.Tensor, eps: float, four_over_six: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    return rmsnorm_nvfp4_triton(x, weight, eps, four_over_six=four_over_six)


@rmsnorm_nvfp4_triton_op.register_fake
def _rmsnorm_nvfp4_triton_fake(x: torch.Tensor, weight: torch.Tensor, eps: float, four_over_six: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape, dtype=torch.bfloat16), x.new_empty(x.shape, dtype=torch.bfloat16)
