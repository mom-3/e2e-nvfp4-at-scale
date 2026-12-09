"""Check CUDA quantizer parity and the lifetime of cached projection weights."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from llm_tokens.chess import projection_precision as precision


def assert_exact(actual, expected):
    torch.testing.assert_close(
        actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16),
        rtol=0, atol=0,
    )


@torch.no_grad()
def check_parity(device):
    for mode in ("nvfp4", "e4m3"):
        torch.compiler.reset()
        for shape, weight in (
            ((512, 512), True),
            ((1536, 512), True),
            ((512, 1536), True),
            ((32, 1, 512), False),
            ((32, 257, 512), False),
            ((5, 27, 1536), False),
            ((1, 1, 512), False),
        ):
            fixture = torch.randn(shape, device=device)
            fixture.flatten()[:2] = torch.tensor([0.0, -0.0], device=device)
            for value in (fixture, fixture.bfloat16(), fixture * 0.003, fixture * 2.0**-110, fixture * 2.0**110):
                assert_exact(
                    precision._quantize_cuda(value, mode, weight),
                    precision.quantize_eager(value, mode, weight=weight),
                )
        print(f"CUDA_PARITY {mode} passed", flush=True)


@torch.no_grad()
def check_triton_layouts(device):
    from llm_tokens.chess.triton_quant import (
        quantize_activation_triton_op, rmsnorm_nvfp4_triton_op, swiglu_nvfp4_triton_op,
    )

    for width in (384, 512, 1024, 1536):
        packed = torch.randn(8, 3, 2 * width, dtype=torch.bfloat16, device=device)
        gate, up = packed.chunk(2, dim=-1)
        gate[..., :2] = gate.new_tensor([0.0, -0.0])
        weight = torch.randn(width, dtype=torch.float32, device=device)
        assert_exact(quantize_activation_triton_op(gate, "nvfp4"),
                     precision.quantize_eager(gate, "nvfp4", weight=False))
        for operation, args in ((swiglu_nvfp4_triton_op, (gate, up)),
                                (rmsnorm_nvfp4_triton_op, (gate, weight, 1e-6))):
            contiguous = tuple(x.contiguous() if torch.is_tensor(x) else x for x in args)
            out, q_out = operation(*args)
            ref, q_ref = operation(*contiguous)
            assert_exact(out, ref)
            assert_exact(q_out, q_ref)
            assert_exact(q_out, precision.quantize_eager(out, "nvfp4", weight=False))
    print("CUDA_TRITON_STRIDES passed", flush=True)


def check_cache(device):
    config = Qwen3Config(
        vocab_size=96, hidden_size=128, intermediate_size=256, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4, head_dim=32, tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(config).to(device)
    precision.install(model, "nvfp4")
    projection = model.model.layers[0].self_attn.q_proj
    activation = torch.randn((2, 5, 128), device=device)
    torch.compiler.reset()
    with torch.no_grad():
        first = projection(activation)
        cached_weight = projection._quantized_weight[2]
        assert_exact(projection(activation), first)
        assert projection._quantized_weight[2] is cached_weight
        projection.weight.add_(0.1)
        updated = torch.nn.functional.linear(
            precision.quantize_eager(activation, "nvfp4", weight=False),
            precision.quantize_eager(projection.weight, "nvfp4", weight=True),
        )
        assert_exact(projection(activation), updated)
        assert projection._quantized_weight[2] is not cached_weight
    current = projection._quantized_weight[2]
    projection(activation).float().sum().backward()
    assert projection.weight.grad is not None
    assert projection._quantized_weight[2] is current
    precision.refresh_quantized_weights(model)
    assert_exact(projection._q_weight_buf, current)
    assert not precision._eager_cuda_quantizers
    print("CUDA_CACHE_BACKWARD passed", flush=True)


if __name__ == "__main__":
    torch.manual_seed(42)
    cuda = torch.device("cuda", 0)
    check_parity(cuda)
    check_triton_layouts(cuda)
    check_cache(cuda)
