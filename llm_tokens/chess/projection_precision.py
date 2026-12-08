"""Shared projection forward and fixed local surrogate backward."""

from functools import cache
import logging

import torch
import torch.nn.functional as F


MODES = ("bf16", "e4m3", "nvfp4", "e4m6")
BACKWARD_MODES = ("fp32", "bf16", "mxfp8_sr", "nvfp4_sr")
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_eager_cuda_quantizers = set()
logger = logging.getLogger(__name__)


@torch.library.custom_op("chess_precision::divide_tensor", mutates_args=(), device_types="cuda")
def _divide_tensor(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    return numerator / denominator


@_divide_tensor.register_fake
def _divide_tensor_fake(numerator, denominator):
    return numerator / denominator


@torch.library.custom_op("chess_precision::divide_scalar", mutates_args=(), device_types="cuda")
def _divide_scalar(numerator: torch.Tensor, denominator: float) -> torch.Tensor:
    return numerator / denominator


@_divide_scalar.register_fake
def _divide_scalar_fake(numerator, denominator):
    return numerator / denominator


def _divide(numerator, denominator):
    if numerator.is_cuda and torch.compiler.is_compiling():
        # Inductor can approximate division with a reciprocal. Keep ATen's
        # rounding at quantizer boundaries where one ULP can change a code.
        if isinstance(denominator, torch.Tensor):
            return _divide_tensor(numerator, denominator)
        return _divide_scalar(numerator, float(denominator))
    return numerator / denominator


def restore_sign(magnitude, source):
    """Restore the sign of a finite input, including signed zeros."""
    if magnitude.is_cuda:
        signed = torch.copysign(magnitude, source)
    else:
        signed = torch.where(source < 0, -magnitude, magnitude)
    return torch.where(source == 0, source, signed)


def e4mx(value, mantissa):
    """Round to a finite E4Mx code point, including gradual underflow."""
    max_value = (2 - 2 ** (1 - mantissa)) * 256
    magnitude = value.abs().clamp(max=max_value)
    min_step = 2 ** (-6 - mantissa)
    exponent = magnitude.clamp_min(2 ** -6).log2().floor()
    # Scalar-base pow lowers on XLA. The exponent is integral for finite values.
    step = torch.pow(2.0, exponent - mantissa).clamp_min(min_step)
    return restore_sign((_divide(magnitude, step).round() * step).clamp_max(max_value), value)


def safe_scale(amax, maximum):
    return _divide(amax, maximum).clamp_min(torch.finfo(torch.float32).tiny)


def quantize_eager(value, mode, *, weight):
    if mode == "bf16":
        return value.to(torch.bfloat16)
    value = value.float()
    if mode == "e4m3":
        block_size = 128
        channels = value.shape[-1]
        pad_channels = -channels % block_size
        if weight:
            outputs = value.shape[-2]
            pad_outputs = -outputs % block_size
            padded = F.pad(value, (0, pad_channels, 0, pad_outputs))
            blocks = padded.unflatten(-1, (-1, block_size)).unflatten(-3, (-1, block_size))
            scale = safe_scale(blocks.abs().amax((-3, -1), keepdim=True), 448)
            decoded = (e4mx(_divide(blocks, scale), 3) * scale).flatten(-2).flatten(-3, -2)
            return decoded[..., :outputs, :channels].to(torch.bfloat16)
        padded = F.pad(value, (0, pad_channels))
        blocks = padded.unflatten(-1, (-1, block_size))
        scale = safe_scale(blocks.abs().amax(-1, keepdim=True), 448)
        decoded = (e4mx(_divide(blocks, scale), 3) * scale).flatten(-2)
        return decoded[..., :channels].to(torch.bfloat16)
    if mode == "e4m6":
        amax = value.abs().amax(tuple(range(value.ndim)), keepdim=True) if weight else value.abs().amax(-1, keepdim=True)
        scale = safe_scale(amax, 504)
        return (e4mx(_divide(value, scale), 6) * scale).to(torch.bfloat16)
    if mode != "nvfp4":
        raise ValueError(mode)
    if value.shape[-1] % 16:
        raise ValueError("NVFP4 projection K must be divisible by 16")
    blocks = value.unflatten(-1, (-1, 16))
    reduce_dims = tuple(range(blocks.ndim)) if weight else (-2, -1)
    amax = blocks.abs().amax(reduce_dims, keepdim=True)
    outer = safe_scale(amax, 448 * 6)
    target = _divide(blocks, outer)
    block_scale = e4mx(_divide(target.abs().amax(-1, keepdim=True), 6), 3)
    denominator = torch.where(block_scale == 0, 1.0, block_scale)
    norm = _divide(target, denominator)
    magnitude = norm.abs()
    # Boundaries between neighbors of the finite E2M1 codebook. Even code indices own ties.
    rounded = torch.where(magnitude > 0.25, 0.5, 0.0)
    for boundary, upper, include_tie in (
        (0.75, 1.0, True), (1.25, 1.5, False), (1.75, 2.0, True),
        (2.5, 3.0, False), (3.5, 4.0, True), (5.0, 6.0, False),
    ):
        take_upper = magnitude >= boundary if include_tie else magnitude > boundary
        rounded = torch.where(take_upper, upper, rounded)
    decoded = (restore_sign(rounded, norm) * block_scale) * outer
    return decoded.flatten(-2).to(torch.bfloat16)


def _quantize_activation(value, mode):
    return quantize_eager(value, mode, weight=False)


def _quantize_weight(value, mode):
    return quantize_eager(value, mode, weight=True)


@cache
def _compiled_quantizer(weight):
    return torch.compile(
        _quantize_weight if weight else _quantize_activation,
        dynamic=True,
        fullgraph=True,
        options={"use_fast_math": False},
    )


def _quantize_cuda(value, mode, weight):
    compiled = _compiled_quantizer(weight)
    if weight:
        return compiled(value, mode)
    # Activation scales are per token. Treating the leading axes as one token
    # axis lets decoding and training share graphs across batch arrangements.
    tokens = value.reshape(-1, value.size(-1))
    return compiled(tokens, mode).reshape(value.shape)


def quantize(value, mode, *, weight):
    if (
        not weight and value.is_cuda and mode in ("nvfp4", "e4m3")
        and (mode == "e4m3" or value.shape[-1] <= 4096)
    ):
        try:
            from llm_tokens.chess.triton_quant import quantize_activation_triton_op
            return quantize_activation_triton_op(value.detach(), mode)
        except Exception as error:
            if not torch.compiler.is_compiling():
                logger.warning("Triton activation quantizer failed for %s; falling back: %s", mode, error)
    key = (mode, weight)
    if (
        value.is_cuda and mode in ("nvfp4", "e4m3", "e4m6")
        and key not in _eager_cuda_quantizers and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
    ):
        from torch._dynamo.exc import BackendCompilerFailed, FailOnRecompileLimitHit, Unsupported
        from torch._inductor.exc import InductorError

        try:
            return _quantize_cuda(value, mode, weight)
        except (BackendCompilerFailed, FailOnRecompileLimitHit, InductorError, Unsupported) as error:
            _eager_cuda_quantizers.add(key)
            logger.warning("CUDA quantizer compilation failed for %s; using eager: %s", mode, error)
    return quantize_eager(value, mode, weight=weight)


def _sr_e5m2_or_e4m3_block32(value, *, mantissa, max_value, min_exp):
    """Block-32 MXFP8 quantize/dequantize along the last axis with unbiased stochastic rounding."""
    value = value.float()
    channels = value.shape[-1]
    pad = -channels % 32
    padded = F.pad(value, (0, pad)) if pad else value
    blocks = padded.unflatten(-1, (-1, 32))
    scale = safe_scale(blocks.abs().amax(-1, keepdim=True), max_value)
    scaled = _divide(blocks, scale)
    magnitude = scaled.abs().clamp(max=max_value)
    min_step = 2.0 ** (min_exp - mantissa)
    exponent = magnitude.clamp_min(2.0 ** min_exp).log2().floor()
    step = torch.pow(2.0, exponent - mantissa).clamp_min(min_step)
    units = _divide(magnitude, step)
    low = units.floor()
    prob = (units - low).clamp(0.0, 1.0)
    rounded = ((low + (torch.rand_like(prob) < prob).float()) * step).clamp_max(max_value)
    decoded = (restore_sign(rounded, scaled) * scale).flatten(-2)
    return decoded[..., :channels]


def _sr_nvfp4_block16(value):
    """Block-16 NVFP4 quantize/dequantize along the last axis with unbiased stochastic rounding."""
    value = value.float()
    channels = value.shape[-1]
    pad = -channels % 16
    padded = F.pad(value, (0, pad)) if pad else value
    blocks = padded.unflatten(-1, (-1, 16))
    outer = safe_scale(blocks.abs().amax((-2, -1), keepdim=True), 448 * 6)
    target = _divide(blocks, outer)
    block_scale = e4mx(_divide(target.abs().amax(-1, keepdim=True), 6), 3)
    denominator = torch.where(block_scale == 0, 1.0, block_scale)
    norm = _divide(target, denominator)
    magnitude = norm.abs().clamp(max=6.0)
    levels = torch.tensor(_E2M1_LEVELS, device=value.device, dtype=torch.float32)
    idx = torch.searchsorted(levels, magnitude, right=True).clamp(1, len(_E2M1_LEVELS) - 1)
    lo = levels[idx - 1]
    hi = levels[idx]
    prob = ((magnitude - lo) / (hi - lo).clamp_min(1e-12)).clamp(0.0, 1.0)
    rounded = torch.where(torch.rand_like(prob) < prob, hi, lo)
    decoded = ((restore_sign(rounded, norm) * block_scale) * outer).flatten(-2)
    return decoded[..., :channels]


def quantize_backward_operand(value, backward_mode, *, is_grad):
    if backward_mode == "mxfp8_sr":
        if is_grad:
            return _sr_e5m2_or_e4m3_block32(value, mantissa=2, max_value=57344.0, min_exp=-14)
        return _sr_e5m2_or_e4m3_block32(value, mantissa=3, max_value=448.0, min_exp=-6)
    if backward_mode == "nvfp4_sr":
        return _sr_nvfp4_block16(value)
    raise ValueError(backward_mode)


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, activation, weight, q_act, q_weight, weight_bf16, backward_mode="fp32"):
        ctx.backward_mode = backward_mode
        act_bf16 = activation if activation.dtype == torch.bfloat16 else activation.to(torch.bfloat16)
        ctx.save_for_backward(act_bf16, weight_bf16)
        return F.linear(q_act, q_weight)

    @staticmethod
    def backward(ctx, grad):
        activation, weight = ctx.saved_tensors
        bmode = ctx.backward_mode
        flat_bf16 = grad.flatten(0, -2)
        if flat_bf16.dtype != torch.bfloat16:
            flat_bf16 = flat_bf16.to(torch.bfloat16)
        act_bf16 = activation.flatten(0, -2)
        if bmode == "fp32":
            flat = flat_bf16.float()
            grad_activation = (flat @ weight.float()).reshape(activation.shape)
            grad_weight = flat.T @ act_bf16.float()
        elif bmode == "bf16":
            grad_activation = (flat_bf16 @ weight).reshape(activation.shape)
            grad_weight = (flat_bf16.T @ act_bf16).float()
        elif bmode in ("mxfp8_sr", "nvfp4_sr"):
            # Re-quantize along each GEMM's contraction axis with unbiased stochastic rounding.
            g_dx = quantize_backward_operand(flat_bf16, bmode, is_grad=True)
            w_dx = quantize_backward_operand(weight.T, bmode, is_grad=False).T
            grad_activation = (g_dx @ w_dx).reshape(activation.shape)
            g_dw = quantize_backward_operand(flat_bf16.T, bmode, is_grad=True)
            a_dw = quantize_backward_operand(act_bf16.T, bmode, is_grad=False).T
            grad_weight = g_dw @ a_dw
        else:
            raise ValueError(bmode)
        if grad_activation.dtype != grad.dtype:
            grad_activation = grad_activation.to(grad.dtype)
        return grad_activation, grad_weight, None, None, None, None


def install(model, mode, backward_mode="fp32"):
    if mode not in MODES:
        raise ValueError(mode)
    if backward_mode not in BACKWARD_MODES:
        raise ValueError(backward_mode)

    # Deduplicate activation quantization across sibling projections that share
    # the exact same input tensor (q/k/v and gate/up): 7 -> 4 quantizes/layer
    # for both training and inference.
    act_cache = [None, None, None]  # [tensor_ref, key, quantized_tensor]

    def quantize_act_cached(activation):
        if mode == "bf16":
            return activation if activation.dtype == torch.bfloat16 else activation.to(torch.bfloat16)
        if activation.is_inference() or torch.compiler.is_compiling():
            with torch.no_grad():
                return quantize(activation.detach(), mode, weight=False)
        key = (activation.data_ptr(), activation._version, activation.shape, activation.stride(), activation.dtype)
        if act_cache[0] is activation and act_cache[1] == key:
            return act_cache[2]
        with torch.no_grad():
            q_act = quantize(activation.detach(), mode, weight=False)
        act_cache[0] = activation
        act_cache[1] = key
        act_cache[2] = q_act
        return q_act

    def get_quantized_weight(module, weight):
        if weight.is_inference() or torch.compiler.is_compiling():
            w_det = weight.detach()
            with torch.no_grad():
                q_w = quantize(w_det, mode, weight=True)
            w_bf16 = w_det if w_det.dtype == torch.bfloat16 else w_det.to(torch.bfloat16)
            return q_w, w_bf16
        key = (weight._version, mode, weight.device, weight.dtype)
        cached = getattr(module, "_quantized_weight", None)
        if cached is None or cached[0] is not weight or cached[1] != key:
            w_det = weight.detach()
            with torch.no_grad():
                q_w = quantize(w_det, mode, weight=True)
            w_bf16 = w_det if w_det.dtype == torch.bfloat16 else w_det.to(torch.bfloat16)
            cached = (weight, key, q_w, w_bf16)
            module._quantized_weight = cached
        return cached[2], cached[3]

    def forward(module, activation):
        weight = module.weight
        q_act = quantize_act_cached(activation)
        q_weight, weight_bf16 = get_quantized_weight(module, weight)
        if torch.is_grad_enabled() or not weight.is_cuda or torch.compiler.is_compiling():
            return Projection.apply(activation, weight, q_act, q_weight, weight_bf16, backward_mode)
        return F.linear(q_act, q_weight)

    def head(module, activation):
        return F.linear(activation.float(), module.weight)

    def bf16_output(module, args, output):
        return output.to(torch.bfloat16)

    from types import MethodType
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    count = 0
    for name, module in model.named_modules():
        if name.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            if not isinstance(module, torch.nn.Linear) or module.bias is not None:
                raise TypeError(name)
            module.forward = MethodType(forward, module)
            count += 1
        if isinstance(module, Qwen3RMSNorm):
            module.register_forward_hook(bf16_output)
    if count != 7 * model.config.num_hidden_layers:
        raise ValueError(f"Unexpected number of wrapped projections: {count}")
    model.get_input_embeddings().register_forward_hook(bf16_output)
    model.get_output_embeddings().forward = MethodType(head, model.get_output_embeddings())


def configure_xla():
    """Keep FP32 reductions on XLA, including backward and the LM head."""
    import os
    from torch_xla import backends

    if any(os.environ.get(flag, "").lower() in {"1", "true", "yes"}
           for flag in ("XLA_USE_BF16", "XLA_DOWNCAST_BF16")):
        raise ValueError("Global XLA BF16 casts are incompatible with FP32 master weights")
    backends.set_mat_mul_precision("highest")


def prepare_training_model(model, mode, optimizer_name, backward_mode="fp32"):
    if optimizer_name.lower() != "adamw":
        raise ValueError("The forward precision study requires AdamW")
    model.float()
    torch.set_float32_matmul_precision("highest")
    install(model, mode, backward_mode=backward_mode)
