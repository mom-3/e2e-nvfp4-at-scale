"""Shared projection forward and fixed local surrogate backward."""

from functools import cache
import logging
import os
import weakref

import torch
import torch.nn.functional as F


MODES = ("bf16", "e4m3", "nvfp4", "nvfp4_w4a16", "e4m6")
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


def _decode_nvfp4(target, block_scale, outer):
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
    return (restore_sign(rounded, norm) * block_scale) * outer


def quantize_eager(value, mode, *, weight):
    four_over_six = mode == "nvfp4_act_4over6"
    if four_over_six:
        if weight:
            raise ValueError("Four Over Six applies only to activations")
        mode = "nvfp4"
    if mode == "nvfp4_w4a16":
        mode = "nvfp4" if weight else "bf16"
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
    block_max = target.abs().amax(-1, keepdim=True)
    scale6 = e4mx(_divide(block_max, 6), 3)
    decoded = _decode_nvfp4(target, scale6, outer)
    if four_over_six:
        scale4 = e4mx(_divide(block_max, 4), 3)
        candidate = _decode_nvfp4(target, scale4, outer)
        # Each scale is already rounded and saturated to the physical E4M3 grid.
        # Minimize block MAE, keeping the original 6-grid on exact ties.
        err4 = (blocks - candidate).abs().sum(-1, dtype=torch.float64, keepdim=True)
        err6 = (blocks - decoded).abs().sum(-1, dtype=torch.float64, keepdim=True)
        decoded = torch.where(err4 < err6, candidate, decoded)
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
    if mode == "nvfp4_w4a16":
        mode = "nvfp4" if weight else "bf16"
    if (
        not weight and value.is_cuda and mode in ("nvfp4", "nvfp4_act_4over6", "e4m3")
        and (mode == "e4m3" or value.shape[-1] <= 4096)
    ):
        try:
            from llm_tokens.chess.triton_quant import quantize_activation_triton_op
            return quantize_activation_triton_op(value.detach(), mode)
        except Exception as error:
            if mode == "nvfp4_act_4over6":
                raise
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
    def forward(ctx, activation, weight, q_act, q_weight, weight_bf16, backward_mode, decoded_backward):
        ctx.backward_mode = backward_mode
        ctx.save_for_backward(q_act if decoded_backward else activation.to(torch.bfloat16), weight_bf16)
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
        return grad_activation, grad_weight, None, None, None, None, None


class _QKVSlice(torch.autograd.Function):
    """Attach the original per-projection surrogate backward to a packed forward slice."""

    @staticmethod
    def forward(ctx, activation, weight, result, backward_act, weight_bf16, backward_mode):
        ctx.backward_mode = backward_mode
        ctx.save_for_backward(backward_act.to(torch.bfloat16), weight_bf16)
        return result

    @staticmethod
    def backward(ctx, grad):
        dx, dw, *_ = Projection.backward(ctx, grad)
        return dx, dw, None, None, None, None


class FusedMultiProjection(torch.autograd.Function):
    """Fused QKV or Gate+Up projection using a single GEMM with per-projection weight scales."""

    @staticmethod
    def forward(ctx, activation, q_act, q_weight_cat, weight_bf16_cat, split_sizes, backward_mode, decoded_backward, *weights):
        ctx.backward_mode = backward_mode
        ctx.split_sizes = split_sizes
        ctx.save_for_backward(q_act if decoded_backward else activation.to(torch.bfloat16), weight_bf16_cat)
        out_cat = F.linear(q_act, q_weight_cat)
        return out_cat.split(split_sizes, dim=-1)

    @staticmethod
    def backward(ctx, *grads):
        activation, weight_cat = ctx.saved_tensors
        bmode = ctx.backward_mode
        split_sizes = ctx.split_sizes
        grad_dtype = grads[0].dtype
        flat_grads = [
            g.flatten(0, -2) if g.dtype == torch.bfloat16 else g.flatten(0, -2).to(torch.bfloat16)
            for g in grads
        ]
        flat_bf16 = torch.cat(flat_grads, dim=-1)
        act_bf16 = activation.flatten(0, -2)
        if bmode == "fp32":
            flat = flat_bf16.float()
            grad_activation = (flat @ weight_cat.float()).reshape(activation.shape)
            grad_weight_cat = flat.T @ act_bf16.float()
        elif bmode == "bf16":
            grad_activation = (flat_bf16 @ weight_cat).reshape(activation.shape)
            grad_weight_cat = (flat_bf16.T @ act_bf16).float()
        elif bmode in ("mxfp8_sr", "nvfp4_sr"):
            g_dx = quantize_backward_operand(flat_bf16, bmode, is_grad=True)
            w_dx = quantize_backward_operand(weight_cat.T, bmode, is_grad=False).T
            grad_activation = (g_dx @ w_dx).reshape(activation.shape)
            g_dw = quantize_backward_operand(flat_bf16.T, bmode, is_grad=True)
            a_dw = quantize_backward_operand(act_bf16.T, bmode, is_grad=False).T
            grad_weight_cat = g_dw @ a_dw
        else:
            raise ValueError(bmode)
        if grad_activation.dtype != grad_dtype:
            grad_activation = grad_activation.to(grad_dtype)
        grad_weights = grad_weight_cat.split(split_sizes, dim=0)
        return (grad_activation, None, None, None, None, None, None, *grad_weights)


class FusedSwiGLUNVFP4(torch.autograd.Function):
    """Fused SwiGLU + NVFP4 quantization forward with exact BF16/FP32 SwiGLU backward."""

    @staticmethod
    def forward(ctx, gate, up, four_over_six):
        from llm_tokens.chess.triton_quant import swiglu_nvfp4_triton_op
        act_bf16, q_act = swiglu_nvfp4_triton_op(gate.detach(), up.detach(), four_over_six)
        ctx.save_for_backward(gate, up)
        ctx.mark_non_differentiable(q_act)
        return act_bf16, q_act

    @staticmethod
    def backward(ctx, grad_act, _grad_q):
        gate, up = ctx.saved_tensors
        g = gate.float()
        u = up.float()
        ga = grad_act.float()
        s = torch.sigmoid(g)
        silu_g = g * s
        grad_up = (ga * silu_g).to(up.dtype)
        grad_gate = (ga * u * s * (1.0 + g * (1.0 - s))).to(gate.dtype)
        return grad_gate, grad_up, None


class FusedRMSNormNVFP4(torch.autograd.Function):
    """Fused Qwen3RMSNorm + NVFP4 quantization forward with exact RMSNorm backward."""

    @staticmethod
    def forward(ctx, x, weight, eps, four_over_six):
        from llm_tokens.chess.triton_quant import rmsnorm_nvfp4_triton_op
        y_bf16, q_y = rmsnorm_nvfp4_triton_op(x.detach(), weight.detach(), float(eps), four_over_six)
        ctx.eps = float(eps)
        ctx.save_for_backward(x, weight)
        ctx.mark_non_differentiable(q_y)
        return y_bf16, q_y

    @staticmethod
    def backward(ctx, grad_y, _grad_q):
        x, weight = ctx.saved_tensors
        x_f = x.float()
        w_f = weight.float()
        gy_f = grad_y.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + ctx.eps)
        x_norm = x_f * inv_rms
        grad_w = (gy_f * x_norm).sum(dim=tuple(range(x_f.ndim - 1))).to(weight.dtype)
        gy_w = gy_f * w_f
        grad_x = (inv_rms * (gy_w - x_norm * (gy_w * x_norm).mean(-1, keepdim=True))).to(x.dtype)
        return grad_x, grad_w, None, None


class _FP32AttentionOutput(torch.autograd.Function):
    """Keep the BF16 O-projection operands and retain its FP32 accumulator."""

    @staticmethod
    def forward(ctx, activation, weight, weight_bf16):
        x = activation.to(torch.bfloat16)
        ctx.save_for_backward(x, weight_bf16)
        ctx.backward_mode = "bf16"
        if x.is_cuda:
            out = torch.mm(x.reshape(-1, x.size(-1)), weight_bf16.T, out_dtype=torch.float32)
            return out.reshape(*x.shape[:-1], weight_bf16.size(0))
        # PyTorch's BF16-input, FP32-output mm overload is CUDA-only.
        return F.linear(x.float(), weight_bf16.float())

    @staticmethod
    def backward(ctx, grad):
        dx, dw, *_ = Projection.backward(ctx, grad)
        return dx, dw, None


def _head_forward(module, activation):
    # A [1, 1, D] last-token view can keep a large batch stride even when
    # contiguous. Use 2-D linear so matmul cannot bypass aligned mm via bmm.
    x = activation.float().reshape(-1, activation.size(-1))
    return F.linear(x, module.weight).reshape(*activation.shape[:-1], module.weight.size(0))


def _bf16_output(module, args, output):
    return output.to(torch.bfloat16)


def _stable_bf16_rmsnorm(forward):
    def stable(hidden_states):
        # On torch 2.9.1 CUDA, <16 rows changes the FP32 reduction tree.
        # Match the large learner's geometry for tiny eager decode batches.
        if hidden_states.is_cuda and not torch.is_grad_enabled():
            width = hidden_states.size(-1)
            rows = hidden_states.numel() // width
            if 0 < rows < 16 and width in (128, 512):
                padded = F.pad(hidden_states.reshape(rows, width), (0, 0, 0, 16 - rows))
                return forward(padded)[:rows].reshape_as(hidden_states)
        return forward(hidden_states)
    return stable


def _install_precision_modules(named_modules, mode, backward_mode, *, decoded_backward,
                               act_four_over_six, paired_rope, fp32_output_projs):
    quantized_only_swiglu = os.environ.get("CHESS_BITEXACT_SWIGLU") == "1"

    # Deduplicate activation quantization across sibling projections that share
    # the exact same input tensor (q/k/v and gate/up): 7 -> 4 quantizes/layer
    # for both training and inference.
    act_cache = [None, None, None]  # [tensor_ref, key, quantized_tensor]

    activation_mode = "nvfp4_act_4over6" if act_four_over_six and mode == "nvfp4" else mode

    def quantize_act_cached(activation):
        if mode in ("bf16", "nvfp4_w4a16"):
            return activation if activation.dtype == torch.bfloat16 else activation.to(torch.bfloat16)
        if torch.compiler.is_compiling() or activation.is_inference():
            with torch.no_grad():
                return quantize(activation.detach(), activation_mode, weight=False)
        key = (activation.data_ptr(), activation._version, activation.shape, activation.stride(), activation.dtype)
        if act_cache[0] is activation and act_cache[1] == key:
            return act_cache[2]
        with torch.no_grad():
            q_act = quantize(activation.detach(), activation_mode, weight=False)
        act_cache[0] = activation
        act_cache[1] = key
        act_cache[2] = q_act
        return q_act

    def get_quantized_weight(module, weight):
        if torch.compiler.is_compiling() and not torch.is_grad_enabled():
            buf = getattr(module, "_q_weight_buf", None)
            if buf is not None:
                return buf, buf  # No surrogate backward operand during decode.
        cacheable = not torch.compiler.is_compiling() and not weight.is_inference()
        key = (weight._version, mode, weight.device, weight.dtype) if cacheable else None
        cached = getattr(module, "_quantized_weight", None) if cacheable else None
        needs_surrogate = torch.is_grad_enabled()
        current = cached is not None and cached[0] is weight and cached[1] == key
        if current and (not needs_surrogate or cached[3] is not None):
            return cached[2], cached[3]
        with torch.inference_mode(False), torch.no_grad():
            if not current:
                q_w = quantize(weight.detach(), mode, weight=True)
                cached = (weight, key, q_w, q_w if decoded_backward or mode == "bf16" else None)
            if needs_surrogate and cached[3] is None:
                cached = (*cached[:3], weight.detach().to(torch.bfloat16))
        if cacheable:
            module._quantized_weight = cached
        return cached[2], cached[3]

    def cache_q_act(activation, q_act):
        if not torch.compiler.is_compiling() and not activation.is_inference():
            key = (activation.data_ptr(), activation._version, activation.shape, activation.stride(), activation.dtype)
            act_cache[0] = activation
            act_cache[1] = key
            act_cache[2] = q_act

    def get_fused_weights(owner, projs, cache_attr):
        weights = tuple(p.weight for p in projs)
        split_sizes = tuple(w.shape[0] for w in weights)
        buf_attr = f"{cache_attr}_buf"
        buf = getattr(owner, buf_attr, None)
        if torch.compiler.is_compiling() and not torch.is_grad_enabled() and buf is not None:
            return buf, buf, split_sizes, weights
        cacheable = not torch.compiler.is_compiling() and not any(w.is_inference() for w in weights)
        key = tuple((w._version, mode, w.device, w.dtype) for w in weights) if cacheable else None
        cached = getattr(owner, cache_attr, None) if cacheable else None
        current = cached is not None and cached[1] == key and all(a is b for a, b in zip(cached[0], weights))
        needs_surrogate = torch.is_grad_enabled() and cache_attr == "_fused_gate_up_weight"
        if current and (not needs_surrogate or cached[3] is not None):
            return cached[2], cached[3], split_sizes, weights
        if not current:
            q_ws = [get_quantized_weight(p, w)[0] for p, w in zip(projs, weights)]
            with torch.inference_mode(False):
                packed = torch.cat(q_ws, dim=0)
            cached = (weights, key, packed, packed if decoded_backward or mode == "bf16" else None)
        # QKV keeps the original, separate per-projection backward operands.
        if needs_surrogate and cached[3] is None:
            operands = [get_quantized_weight(p, w)[1] for p, w in zip(projs, weights)]
            cached = (*cached[:3], torch.cat(operands, dim=0))
        if cacheable:
            setattr(owner, cache_attr, cached)
        return cached[2], cached[3], split_sizes, weights

    def fused_multi_linear(owner, projs, activation, cache_attr):
        q_act = quantize_act_cached(activation)
        q_w_cat, w_bf16_cat, split_sizes, weights = get_fused_weights(owner, projs, cache_attr)
        if torch.is_grad_enabled():
            return FusedMultiProjection.apply(
                activation, q_act, q_w_cat, w_bf16_cat, split_sizes, backward_mode, decoded_backward, *weights
            )
        return F.linear(q_act, q_w_cat).split(split_sizes, dim=-1)

    def linear_with_quantized_input(module, activation, q_act):
        weight = module.weight
        q_weight, weight_bf16 = get_quantized_weight(module, weight)
        if torch.is_grad_enabled():
            return Projection.apply(activation, weight, q_act, q_weight, weight_bf16, backward_mode, decoded_backward)
        return F.linear(q_act, q_weight)

    def forward(module, activation):
        return linear_with_quantized_input(module, activation, quantize_act_cached(activation))

    def fp32_output_forward(module, activation):
        q_weight, _ = get_quantized_weight(module, module.weight)
        return _FP32AttentionOutput.apply(activation, module.weight, q_weight)

    def make_fused_rmsnorm_forward(orig_forward):
        def rmsnorm_forward(module, hidden_states):
            if (
                mode == "nvfp4" and hidden_states.is_cuda
                and hidden_states.shape[-1] <= 4096 and hidden_states.shape[-1] % 16 == 0
                and (not torch.compiler.is_compiling() or not torch.is_grad_enabled())
            ):
                y_bf16, q_y = FusedRMSNormNVFP4.apply(hidden_states, module.weight, module.variance_epsilon, act_four_over_six)
                cache_q_act(y_bf16, q_y)
                return y_bf16
            return orig_forward(hidden_states)
        return rmsnorm_forward

    def swiglu_down(module, gate, up):
        return module.down_proj(module.act_fn(gate) * up)

    def nvfp4_swiglu_down(module, gate, up):
        if (
            gate.is_cuda and gate.shape[-1] <= 4096 and gate.shape[-1] % 16 == 0
            and (not torch.compiler.is_compiling() or not torch.is_grad_enabled())
        ):
            has_hooks = module.down_proj._forward_hooks or module.down_proj._forward_pre_hooks
            if quantized_only_swiglu and not torch.is_grad_enabled() and not has_hooks:
                from llm_tokens.chess.triton_quant import swiglu_nvfp4_quantized_op
                q_act = swiglu_nvfp4_quantized_op(gate, up, act_four_over_six)
                q_weight, _ = get_quantized_weight(module.down_proj, module.down_proj.weight)
                return F.linear(q_act, q_weight)
            act_bf16, q_act = FusedSwiGLUNVFP4.apply(gate, up, act_four_over_six)
            if has_hooks:
                cache_q_act(act_bf16, q_act)
                return module.down_proj(act_bf16)
            return linear_with_quantized_input(module.down_proj, act_bf16, q_act)
        return swiglu_down(module, gate, up)

    apply_swiglu = nvfp4_swiglu_down if mode == "nvfp4" else swiglu_down

    def mlp_forward(module, x):
        gate, up = fused_multi_linear(module, (module.gate_proj, module.up_proj), x, "_fused_gate_up_weight")
        return apply_swiglu(module, gate, up)

    def install_fused_qkv(attn):
        # Keep the upstream API and honor individual projection hooks. Q, K and V
        # travel as local tensors, so parent/child installation order is immaterial.
        from functools import wraps
        from transformers.models.qwen3.modeling_qwen3 import (
            ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb, eager_attention_forward,
        )

        upstream = attn.forward

        @wraps(upstream)
        def attention_forward(hidden_states, position_embeddings, attention_mask,
                              past_key_value=None, cache_position=None, **kwargs):
            projs = (attn.q_proj, attn.k_proj, attn.v_proj)
            backend = attn.config._attn_implementation
            if ((torch.is_grad_enabled() and (torch.compiler.is_compiling() or backward_mode != "fp32"))
                    or hidden_states.device.type not in ("cuda", "cpu") or backend not in ("eager", "sdpa")
                    or kwargs.get("output_attentions", False)
                    or any(p._forward_hooks or p._forward_pre_hooks for p in projs)):
                return upstream(hidden_states, position_embeddings, attention_mask,
                                past_key_value=past_key_value, cache_position=cache_position, **kwargs)
            packed, _, sizes, _ = get_fused_weights(attn, projs, "_fused_qkv_weight")
            with torch.no_grad():
                q_act = quantize_act_cached(hidden_states)
                projected = F.linear(q_act, packed).split(sizes, dim=-1)
            if torch.is_grad_enabled():
                projected = tuple(
                    _QKVSlice.apply(hidden_states, p.weight, value, q_act if decoded_backward else hidden_states,
                                    get_quantized_weight(p, p.weight)[1], backward_mode)
                    for p, value in zip(projs, projected)
                )
            q, k, v = projected
            shape = (*hidden_states.shape[:-1], -1, attn.head_dim)
            q = attn.q_norm(q.reshape(shape)).transpose(1, 2)
            k = attn.k_norm(k.reshape(shape)).transpose(1, 2)
            v = v.reshape(shape).transpose(1, 2)
            cos, sin = position_embeddings
            rotary = apply_rotary_pos_emb
            if (paired_rope and q.is_cuda and backend == "sdpa" and not attn.training
                    and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                    and not attn._forward_hooks and not attn._forward_pre_hooks
                    and not hasattr(attn, "_chess_attention_options")):
                from llm_tokens.chess.triton_rope import paired_rotary, supports_paired_rotary
                if supports_paired_rotary(q, k, cos, sin):
                    rotary = paired_rotary
            q, k = rotary(q, k, cos, sin)
            if past_key_value is not None:
                k, v = past_key_value.update(
                    k, v, attn.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position},
                )
            attention = eager_attention_forward if backend == "eager" else ALL_ATTENTION_FUNCTIONS[backend]
            out, weights = attention(attn, q, k, v, attention_mask,
                                     dropout=attn.attention_dropout if attn.training else 0.0,
                                     scaling=attn.scaling, sliding_window=attn.sliding_window, **kwargs)
            return attn.o_proj(out.reshape(*hidden_states.shape[:-1], -1).contiguous()), weights

        attn.forward = attention_forward

    from types import MethodType
    import transformers
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3MLP, Qwen3RMSNorm
    count = 0
    leaves = []
    groups = []
    for name, module in named_modules:
        leaf = name.split(".")[-1]
        if leaf in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            if not isinstance(module, torch.nn.Linear) or module.bias is not None:
                raise TypeError(name)
            fp32_output = module in fp32_output_projs
            module.forward = MethodType(fp32_output_forward if fp32_output else forward, module)
            module._chess_projection_mode = mode
            module._chess_projection_fp32_output = fp32_output
            count += 1
            leaves.append(module)
        if isinstance(module, Qwen3RMSNorm):
            if mode == "nvfp4" and leaf in ("input_layernorm", "post_attention_layernorm"):
                module.forward = MethodType(make_fused_rmsnorm_forward(module.forward), module)
            # The fused NVFP4 kernel already assigns one program per row.
            # Keep its cached quantized activation, stabilize native Q/K and final norms.
            elif mode in ("bf16", "nvfp4") and os.environ.get("CHESS_KL0_RMSNORM") == "1":
                module.forward = _stable_bf16_rmsnorm(module.forward)
            module.register_forward_hook(_bf16_output)
        if isinstance(module, Qwen3MLP):
            module.forward = MethodType(mlp_forward, module)
            groups.append((module, (module.gate_proj, module.up_proj), "_fused_gate_up_weight"))
        if isinstance(module, Qwen3Attention) and transformers.__version__ == "4.51.3":
            install_fused_qkv(module)
            groups.append((module, (module.q_proj, module.k_proj, module.v_proj), "_fused_qkv_weight"))
    packed_projs = {proj for _, projs, _ in groups for proj in projs}
    separate_projs = [proj for proj in leaves if proj not in packed_projs]

    def refresh():
        for proj in separate_projs:
            q_w, _ = get_quantized_weight(proj, proj.weight)
            _refresh_buffer(proj, "_q_weight_buf", q_w)
        for owner, projs, attr in groups:
            packed, _, sizes, _ = get_fused_weights(owner, projs, attr)
            if _refresh_buffer(owner, attr + "_buf", packed):
                # Individual fallbacks and the fused GEMM share one stable allocation.
                for proj, view in zip(projs, getattr(owner, attr + "_buf").split(sizes)):
                    proj._q_weight_buf = view

    return count, refresh


def install(model, mode, backward_mode="fp32", *, decoded_backward=False, act_four_over_six=False, tm_layout=False,
            attn_bf16=False, last2_bf16=False):
    from types import MethodType

    if mode not in MODES or backward_mode not in BACKWARD_MODES:
        raise ValueError(f"Unknown projection precision {mode}/{backward_mode}")
    layout_flags = (tm_layout, attn_bf16, last2_bf16)
    if sum(bool(f) for f in layout_flags) > 1:
        raise ValueError("tm_layout, attn_bf16, and last2_bf16 are mutually exclusive")
    if (decoded_backward or act_four_over_six or any(layout_flags)) and mode != "nvfp4":
        raise ValueError("The TM ablations require an NVFP4 base")
    if (decoded_backward or any(layout_flags)) and backward_mode != "bf16":
        raise ValueError("Decoded backward and the TM layouts require BF16 backward")

    named_modules = list(model.named_modules())
    by_mode = {mode: named_modules}
    fp32_output_projs = set()
    if any(layout_flags):
        layers = model.model.layers
        if model.config.model_type != "qwen3" or len(layers) != 12 or model.config.num_hidden_layers != 12:
            raise ValueError("The TM layouts require the 12-block Qwen3 chess model")
        # Fused layernorm and SwiGLU must use the same quantizer as their consumers.
        nvfp4_modules = set()
        if tm_layout:
            for layer in layers[:10]:
                nvfp4_modules.update(layer.mlp.modules())
                nvfp4_modules.add(layer.post_attention_layernorm)
            fp32_output_projs = {layer.self_attn.o_proj for layer in layers}
        elif attn_bf16:
            for layer in layers:
                nvfp4_modules.update(layer.mlp.modules())
                nvfp4_modules.add(layer.post_attention_layernorm)
        elif last2_bf16:
            for layer in layers[:10]:
                nvfp4_modules.update(layer.modules())
        by_mode = {"nvfp4": [], "bf16": []}
        for name, module in named_modules:
            by_mode["nvfp4" if module in nvfp4_modules else "bf16"].append((name, module))

    paired_rope = mode == "nvfp4" and os.environ.get("CHESS_BITEXACT_ROPE") == "1"
    count = 0
    refreshers = []
    for site_mode, group in by_mode.items():
        installed, refresh = _install_precision_modules(
            group, site_mode, backward_mode, decoded_backward=decoded_backward and site_mode == "nvfp4",
            act_four_over_six=act_four_over_six and site_mode == "nvfp4",
            paired_rope=paired_rope, fp32_output_projs=fp32_output_projs,
        )
        count += installed
        refreshers.append(refresh)

    if count != 7 * model.config.num_hidden_layers:
        raise ValueError(f"Unexpected number of wrapped projections: {count}")
    model.get_input_embeddings().register_forward_hook(_bf16_output)
    head = model.get_output_embeddings()
    head.forward = MethodType(_head_forward, head)
    model._projection_precision_mode = mode
    model._projection_backward_precision = backward_mode
    model._projection_decoded_backward = decoded_backward
    model._projection_act_four_over_six = act_four_over_six
    model._projection_tm_layout = tm_layout
    model._projection_attn_bf16 = attn_bf16
    model._projection_last2_bf16 = last2_bf16

    def refresh_all():
        for refresh in refreshers:
            refresh()

    model._refresh_projection_buffers = refresh_all


def _refresh_buffer(module, name, source):
    # The eager cache replaces its immutable tensor on a weight epoch change.
    # A weak reference avoids keeping the previous epoch's weights alive.
    ref = getattr(module, name + "_source", None)
    if ref is not None and ref() is source:
        return False
    buf = getattr(module, name, None)
    new_storage = buf is None or buf.shape != source.shape or buf.device != source.device or buf.dtype != source.dtype
    if new_storage:
        with torch.inference_mode(False):
            setattr(module, name, source.clone())
    else:
        buf.copy_(source)
    setattr(module, name + "_source", weakref.ref(source))
    return new_storage


@torch.no_grad()
def refresh_quantized_weights(model):
    """Prepare stable-address decode weights using the current per-projection eager caches."""
    refresh = getattr(model, "_refresh_projection_buffers", None)
    if refresh is not None:
        refresh()


def configure_xla():
    """Keep FP32 reductions on XLA, including backward and the LM head."""
    import os
    from torch_xla import backends

    if any(os.environ.get(flag, "").lower() in {"1", "true", "yes"}
           for flag in ("XLA_USE_BF16", "XLA_DOWNCAST_BF16")):
        raise ValueError("Global XLA BF16 casts are incompatible with FP32 master weights")
    backends.set_mat_mul_precision("highest")


def prepare_training_model(model, mode, optimizer_name, backward_mode="fp32", *,
                           decoded_backward=False, act_four_over_six=False, tm_layout=False,
                           attn_bf16=False, last2_bf16=False):
    if optimizer_name.lower() != "adamw":
        raise ValueError("The forward precision study requires AdamW")
    model.float()
    torch.set_float32_matmul_precision("highest")
    install(model, mode, backward_mode=backward_mode, decoded_backward=decoded_backward,
            act_four_over_six=act_four_over_six, tm_layout=tm_layout,
            attn_bf16=attn_bf16, last2_bf16=last2_bf16)
