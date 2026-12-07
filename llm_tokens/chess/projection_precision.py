"""Shared projection forward and fixed local surrogate backward."""

from functools import cache
import logging

import torch
import torch.nn.functional as F


MODES = ("bf16", "e4m3", "nvfp4", "e4m6")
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
        and not torch.compiler.is_compiling() and not torch.is_grad_enabled()
        and (mode == "e4m3" or value.shape[-1] <= 4096)
    ):
        try:
            from llm_tokens.chess.triton_quant import quantize_activation_triton
            return quantize_activation_triton(value, mode)
        except Exception as error:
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


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, activation, weight, mode):
        ctx.save_for_backward(activation.to(torch.bfloat16), weight.to(torch.bfloat16))
        return F.linear(quantize(activation, mode, weight=False), quantize(weight, mode, weight=True))

    @staticmethod
    def backward(ctx, grad):
        activation, weight = ctx.saved_tensors
        flat = grad.flatten(0, -2).to(torch.bfloat16).float()
        grad_activation = (flat @ weight.float()).reshape(activation.shape)
        grad_weight = flat.T @ activation.flatten(0, -2).float()
        return grad_activation.to(grad.dtype), grad_weight, None


def install(model, mode):
    if mode not in MODES:
        raise ValueError(mode)

    # Deduplicate activation quantization across sibling projections that share
    # the exact same input tensor (q/k/v and gate/up): 7 -> 4 quantizes/layer.
    act_cache = [None, None, None]  # [tensor_ref, key, quantized_tensor]

    def quantize_act_cached(activation):
        if mode == "bf16":
            return activation.to(torch.bfloat16)
        if activation.is_inference():
            return quantize(activation, mode, weight=False)
        key = (activation.data_ptr(), activation._version, activation.shape, activation.stride(), activation.dtype)
        if act_cache[0] is activation and act_cache[1] == key:
            return act_cache[2]
        q_act = quantize(activation, mode, weight=False)
        act_cache[0] = activation
        act_cache[1] = key
        act_cache[2] = q_act
        return q_act

    def forward(module, activation):
        weight = module.weight
        if torch.is_grad_enabled() or not weight.is_cuda or torch.compiler.is_compiling():
            module.__dict__.pop("_quantized_weight", None)
            act_cache[:] = [None, None, None]
            return Projection.apply(activation, weight, mode)
        if weight.is_inference():
            return F.linear(quantize_act_cached(activation), quantize(weight, mode, weight=True))

        key = (weight._version, mode, weight.device, weight.dtype)
        cached = getattr(module, "_quantized_weight", None)
        if cached is None or cached[0] is not weight or cached[1] != key:
            cached = (weight, key, quantize(weight.detach(), mode, weight=True))
            module._quantized_weight = cached
        return F.linear(quantize_act_cached(activation), cached[2])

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


def prepare_training_model(model, mode, optimizer_name):
    if optimizer_name.lower() != "adamw":
        raise ValueError("The forward precision study requires AdamW")
    model.float()
    torch.set_float32_matmul_precision("highest")
    install(model, mode)
