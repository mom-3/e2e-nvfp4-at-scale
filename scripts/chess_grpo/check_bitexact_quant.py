"""Compare production NVFP4 kernel specializations word for word on a CUDA device."""

import json
import os
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from transformers import Qwen3Config, Qwen3ForCausalLM

from llm_tokens.chess import projection_precision, triton_quant as quant


@triton.jit
def _compare_scales(start, end, mismatch_ptr, first_ptr, BLOCK: tl.constexpr):
    bits = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = bits.to(tl.float32, bitcast=True)
    slow = quant._e4m3_round(value).to(tl.int32, bitcast=True)
    fast = quant._nvfp4_block_scale(value, True).to(tl.int32, bitcast=True)
    different = (bits < end) & (slow != fast)
    count = tl.sum(different.to(tl.int32), 0)
    if count:
        tl.atomic_add(mismatch_ptr, count)
        tl.atomic_min(first_ptr, tl.min(tl.where(different, bits, 0x7fffffff), 0))


def check_all_scale_words():
    # Include positive subnormals, every halfway/nextafter case and +infinity.
    stop = 0x7f800001
    chunk = 1 << 24
    block = 512
    mismatches = torch.zeros((), dtype=torch.int32, device="cuda")
    first_mismatch = torch.full_like(mismatches, 0x7fffffff)
    for start in range(0, stop, chunk):
        end = min(start + chunk, stop)
        _compare_scales[(triton.cdiv(end - start, block),)](
            start, end, mismatches, first_mismatch, BLOCK=block)
    count = mismatches.item()
    if count:
        raise AssertionError(f"{count} scale mismatches, first FP32 encoding {first_mismatch.item():#010x}")
    return stop


def check_words(name, result, reference):
    assert result.shape == reference.shape and result.stride() == reference.stride(), name
    assert result.dtype == reference.dtype == torch.bfloat16, name
    got = result.view(torch.int16)
    expected = reference.view(torch.int16)
    if not torch.equal(got, expected):
        index = tuple((got != expected).nonzero()[0].tolist())
        raise AssertionError(f"{name} at {index}, bits {got[index].item()} vs {expected[index].item()}")
    return got.numel()


def check_kernel_inputs(gate, up, weight):
    with patch.object(quant, "_SCALE_EXPONENT_BITS", False):
        reference = quant.quantize_activation_triton_op(gate, "nvfp4")
        raw, swi = quant.swiglu_nvfp4_triton_op(gate, up)
        norm, norm_q = quant.rmsnorm_nvfp4_triton_op(gate, weight, 1e-6)
        words = check_words("single_output_only", quant.swiglu_nvfp4_quantized_op(gate, up), swi)
    with patch.object(quant, "_SCALE_EXPONENT_BITS", True):
        words += check_words("activation", quant.quantize_activation_triton_op(gate, "nvfp4"), reference)
        for name, result, expected in (
            ("swiglu", quant.swiglu_nvfp4_triton_op(gate, up), (raw, swi)),
            ("rmsnorm", quant.rmsnorm_nvfp4_triton_op(gate, weight, 1e-6), (norm, norm_q)),
        ):
            for actual, wanted in zip(result, expected, strict=True):
                words += check_words(name, actual, wanted)
        words += check_words("combined", quant.swiglu_nvfp4_quantized_op(gate, up), swi)
    return words


def check_mlp_dispatch():
    cfg = Qwen3Config(vocab_size=85, hidden_size=128, intermediate_size=256, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32)
    original = Qwen3ForCausalLM(cfg)
    fixture = torch.randn((4, 7, 128), device="cuda", dtype=torch.bfloat16)
    histories = []
    for enabled in (False, True):
        model = Qwen3ForCausalLM(cfg)
        model.load_state_dict(original.state_dict())
        model.cuda()
        with patch.dict(os.environ, CHESS_BITEXACT_SWIGLU=str(int(enabled))):
            projection_precision.install(model, "nvfp4", backward_mode="bf16")
        mlp = model.model.layers[0].mlp
        raw_inputs = []

        def record_input(module, args):
            raw_inputs.append(args[0].detach().clone())

        with patch.object(quant, "_SCALE_EXPONENT_BITS", enabled), patch.object(
            quant, "swiglu_nvfp4_quantized_op", wraps=quant.swiglu_nvfp4_quantized_op
        ) as quantized_only:
            with torch.no_grad():
                plain = mlp(fixture)
                assert quantized_only.call_count == int(enabled)
                handle = mlp.down_proj.register_forward_pre_hook(record_input)
                try:
                    hooked = mlp(fixture)
                finally:
                    handle.remove()
                assert len(raw_inputs) == 1
            with torch.enable_grad():
                x = fixture.detach().requires_grad_(True)
                out = mlp(x)
                out.float().sum().backward()
            assert quantized_only.call_count == int(enabled)
            history = [plain, hooked, *raw_inputs, out.detach(), x.grad, *(p.grad for p in mlp.parameters())]
            histories.append([t.contiguous().view(torch.uint8).clone() for t in history])
    for i, (actual, expected) in enumerate(zip(*histories, strict=True)):
        assert torch.equal(actual, expected), f"MLP/gradient tensor {i}"
    return sum(t.numel() for t in histories[0])


@torch.no_grad()
def main():
    torch.manual_seed(42)
    scale_words = check_all_scale_words()
    tensor_words = 0
    for width in (16, 384, 512, 1024, 1536, 4096):
        weight = torch.randn(width, device="cuda", dtype=torch.float32)
        for rows in (0, 1, 17, 128, 256):
            packed = torch.randn((rows, 2 * width), dtype=torch.bfloat16, device="cuda")
            gate, up = packed.chunk(2, dim=-1)
            if rows:
                gate[:, :8] = gate.new_tensor([0., -0., 0.25, -0.75, 1.25, -1.75, 2.5, -5.])
                up[0].zero_()
            if rows > 1:
                # Test disparate row and block scales, including gradual underflow.
                gate[1, ::2] *= 2.**-95
                gate[-1, :16] *= 2.**32
            tensor_words += check_kernel_inputs(gate, up, weight)
    mlp_bytes = check_mlp_dispatch()
    print(json.dumps({"device": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
                      "scale_words": scale_words, "bf16_tensor_words": tensor_words,
                      "mlp_and_gradient_bytes": mlp_bytes, "mismatches": 0}))


if __name__ == "__main__":
    main()
