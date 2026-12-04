"""Shared projection forward and fixed local surrogate backward."""

import torch
import torch.nn.functional as F


MODES = ("bf16", "e4m3", "nvfp4", "e4m6")


def restore_sign(magnitude, source):
    """Restore the sign of a finite input, including signed zeros, on XLA."""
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
    return restore_sign(((magnitude / step).round() * step).clamp_max(max_value), value)


def safe_scale(amax, maximum):
    return (amax / maximum).clamp_min(torch.finfo(torch.float32).tiny)


def quantize(value, mode, *, weight):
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
            decoded = (e4mx(blocks / scale, 3) * scale).flatten(-2).flatten(-3, -2)
            return decoded[..., :outputs, :channels].to(torch.bfloat16)
        padded = F.pad(value, (0, pad_channels))
        blocks = padded.unflatten(-1, (-1, block_size))
        scale = safe_scale(blocks.abs().amax(-1, keepdim=True), 448)
        decoded = (e4mx(blocks / scale, 3) * scale).flatten(-2)
        return decoded[..., :channels].to(torch.bfloat16)
    if mode == "e4m6":
        amax = value.abs().amax(tuple(range(value.ndim)), keepdim=True) if weight else value.abs().amax(-1, keepdim=True)
        scale = safe_scale(amax, 504)
        return (e4mx(value / scale, 6) * scale).to(torch.bfloat16)
    if mode != "nvfp4":
        raise ValueError(mode)
    if value.shape[-1] % 16:
        raise ValueError("NVFP4 projection K must be divisible by 16")
    blocks = value.unflatten(-1, (-1, 16))
    reduce_dims = tuple(range(blocks.ndim)) if weight else (-2, -1)
    amax = blocks.abs().amax(reduce_dims, keepdim=True)
    outer = safe_scale(amax, 448 * 6)
    target = blocks / outer
    block_scale = e4mx(target.abs().amax(-1, keepdim=True) / 6, 3)
    denominator = torch.where(block_scale == 0, 1.0, block_scale)
    norm = target / denominator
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

    def forward(module, activation):
        return Projection.apply(activation, module.weight, mode)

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
