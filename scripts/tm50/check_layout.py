"""CPU assertions for all 84 projection sites, cached decoding, and clean-SFT step-zero identity."""

import argparse
import gc
from unittest.mock import Mock, PropertyMock, patch

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from llm_tokens.chess.projection_precision import (
    _FP32AttentionOutput, prepare_training_model, quantize_eager, refresh_quantized_weights,
)


def tiny_model():
    cfg = Qwen3Config(vocab_size=85, hidden_size=64, intermediate_size=128, num_hidden_layers=12,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, rope_theta=1_000_000)
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg)


def step_zero_logits(model):
    ids = torch.tensor([[1, 4, 8, 2, 3, 6, 2], [1, 16, 4, 5, 12, 7, 14]])
    with torch.inference_mode():
        model.eval()
        dense = model(ids, use_cache=False).logits.clone()
        prefill = model(ids[:, :-1], use_cache=True)
        decode = model(ids[:, -1:], past_key_values=prefill.past_key_values, use_cache=True).logits.clone()
    model.train()
    dense_train = model(ids, use_cache=False).logits.detach()
    return dense, decode, dense_train


def check_step_zero(path):
    def run(decoded):
        if path:
            model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32,
                                                         attn_implementation="sdpa")
            cfg = model.config
            assert (cfg.num_hidden_layers, cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size) == (12, 85, 512, 1536)
            assert cfg.rope_theta == 1_000_000
            torch.testing.assert_close(model.model.rotary_emb.inv_freq[32], torch.tensor(1 / 3000), atol=0, rtol=1e-6)
        else:
            torch.manual_seed(42)
            model = tiny_model()
        prepare_training_model(model, "nvfp4", "adamw", backward_mode="bf16", decoded_backward=decoded)
        assert model._projection_decoded_backward == decoded
        assert not model._projection_tm_layout and not model._projection_act_four_over_six
        for layer in model.model.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
                         layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                assert proj._chess_projection_mode == "nvfp4" and not proj._chess_projection_fp32_output
        return step_zero_logits(model)

    baseline = run(False)
    gc.collect()
    treated = run(True)
    for label, a, b in zip(("dense eval", "cache decode", "dense learner"), baseline, treated):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert a.dtype == b.dtype
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), label
    print(f"T01 == A00, bit-identical FP32 step-0 logits in dense eval, cached decode and dense learner ({path or 'fixture'})",
          flush=True)


def check_layout(combined):
    torch.manual_seed(63)
    model = tiny_model()
    prepare_training_model(model, "nvfp4", "adamw", backward_mode="bf16", tm_layout=True,
                           decoded_backward=combined, act_four_over_six=combined)
    assert model._projection_tm_layout and model._projection_backward_precision == "bf16"
    count_w4 = count_bf16 = count_fp32_out = 0
    nv_act_mode = "nvfp4_act_4over6" if combined else "nvfp4"
    with torch.no_grad():
        refresh_quantized_weights(model)
        for i, layer in enumerate(model.model.layers):
            a, m = layer.self_attn, layer.mlp
            assert "forward" not in vars(layer.input_layernorm)
            assert ("forward" in vars(layer.post_attention_layernorm)) == (i < 10)
            for name, proj in (("q", a.q_proj), ("k", a.k_proj), ("v", a.v_proj), ("o", a.o_proj),
                               ("gate", m.gate_proj), ("up", m.up_proj), ("down", m.down_proj)):
                w4 = i < 10 and name in ("gate", "up", "down")
                is_o = name == "o"
                count_w4 += w4
                count_bf16 += not w4
                count_fp32_out += is_o
                expected_mode = "nvfp4" if w4 else "bf16"
                assert proj._chess_projection_mode == expected_mode
                assert proj._chess_projection_fp32_output == is_o
                w = quantize_eager(proj.weight, expected_mode, weight=True)
                assert torch.equal(proj._q_weight_buf, w), (i, name, "refresh")
                x = torch.randn(2, 3, proj.weight.shape[1])
                xq = quantize_eager(x, nv_act_mode if w4 else "bf16", weight=False)
                expected = F.linear(xq.float(), w.float()) if is_o else F.linear(xq, w)
                actual = proj(x)
                assert actual.dtype == expected.dtype and torch.equal(actual, expected), (i, name, "direct")
                if is_o:
                    assert not torch.equal(actual, actual.bfloat16().float()), (i, "rounded attention output")
            # The packed gate/up GEMM bypasses the two leaf forward methods.
            x = torch.randn(2, 3, model.config.hidden_size, dtype=torch.bfloat16)
            mode = "nvfp4" if i < 10 else "bf16"
            amode = nv_act_mode if i < 10 else "bf16"
            xq = quantize_eager(x, amode, weight=False)
            packed = torch.cat([quantize_eager(proj.weight, mode, weight=True) for proj in (m.gate_proj, m.up_proj)])
            assert torch.equal(m._fused_gate_up_weight_buf, packed)
            qkv = torch.cat([proj.weight.bfloat16() for proj in (a.q_proj, a.k_proj, a.v_proj)])
            assert torch.equal(a._fused_qkv_weight_buf, qkv)
            gate, up = F.linear(xq, packed).chunk(2, dim=-1)
            inner = quantize_eager(F.silu(gate) * up, amode, weight=False)
            expected = F.linear(inner, quantize_eager(m.down_proj.weight, mode, weight=True))
            assert torch.equal(m(x), expected), (i, "fused MLP")
    assert (count_w4, count_bf16, count_fp32_out) == (30, 54, 12)

    # An FP32 result must keep the requested BF16 surrogate even when autograd
    # receives a non-BF16 gradient from the FP32 residual.
    p = model.model.layers[0].self_attn.o_proj
    x = torch.randn(2, 3, p.in_features, requires_grad=True)
    y = p(x)
    g = torch.randn_like(y)
    y.backward(g)
    gx = g.bfloat16().reshape(-1, p.out_features)
    assert torch.equal(x.grad, (gx @ p.weight.detach().bfloat16()).reshape_as(x).float())
    assert torch.equal(p.weight.grad, (gx.T @ x.detach().bfloat16().reshape(-1, p.in_features)).float())
    assert not torch.equal(y, F.linear(x.detach().bfloat16(), p.weight.detach().bfloat16()).float())

    # Observe the outer attention API in both upstream/differentiable and
    # packed/no-grad execution. Keep the same state_dict keys as the SFT.
    traces = []
    def observe(_module, _args, output):
        traces.append(output[0].dtype)
    handles = [layer.self_attn.register_forward_hook(observe) for layer in model.model.layers]
    try:
        dense, decode, dense_train = step_zero_logits(model)
        assert all(torch.isfinite(z).all() for z in (dense, decode, dense_train))
        assert traces == [torch.float32] * (4 * len(model.model.layers))
    finally:
        for handle in handles:
            handle.remove()

    fresh = tiny_model()
    fresh.load_state_dict(model.state_dict(), strict=True)
    print(f"T{4 if combined else 3:02d}: 30 W4A4 MLP projections, 54 BF16 projections, 12 verified FP32 outputs, "
          "packed QKV + gate/up buffers, BF16 O backward, cached and learner forwards passed", flush=True)


def check_cuda_output_call_on_cpu():
    x = torch.randn(3, 2, 16).transpose(0, 1)
    w = torch.randn(5, 16)
    w_bf = w.bfloat16()
    expected = F.linear(x.bfloat16().float(), w_bf.float())
    # CPU stock 2.9 has the Python overload but no CPU kernel for BF16 -> FP32.
    def cpu_mm(a, b, *, out_dtype):
        assert a.dtype == b.dtype == torch.bfloat16 and out_dtype == torch.float32
        assert torch.equal(a, x.bfloat16().reshape(6, 16))
        assert torch.equal(b, w_bf.T)
        return a.float() @ b.float()
    with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True), \
            patch.object(torch, "mm", side_effect=cpu_mm) as mm:
        out = _FP32AttentionOutput.forward(Mock(), x, w, w_bf)
    mm.assert_called_once()
    assert out.dtype == torch.float32 and out.shape == (2, 3, 5)
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)
    print("CPU CUDA-dispatch stub verified BF16 mm operands, FP32 out_dtype and output shape", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", help="Extracted clean SFT directory for T01/A00 step-zero logits")
    args = parser.parse_args()
    torch.set_num_threads(2)
    check_cuda_output_call_on_cpu()
    check_step_zero(args.model_dir)
    check_layout(False)
    check_layout(True)
