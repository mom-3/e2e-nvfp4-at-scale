"""Check the two 50M archive configs and the pilot forward/backward paths on CPU."""

import argparse
import inspect
import math
import tempfile
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoConfig, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from llm_tokens.chess import projection_precision as precision
from llm_tokens.chess.rope import load_sft_config


def check_rope(parent, baseline):
    assert transformers.__version__ == "4.51.3"
    assert AutoConfig.from_pretrained(parent).rope_theta == 10000
    config = load_sft_config(parent, 3072)
    reference = AutoConfig.from_pretrained(baseline)
    assert config.rope_theta == reference.rope_theta == 1000000
    with tempfile.TemporaryDirectory() as saved:
        config.save_pretrained(saved)
        config = AutoConfig.from_pretrained(saved)
    assert config.rope_theta == 1000000
    actual = Qwen3RotaryEmbedding(config).inv_freq
    torch.testing.assert_close(actual, Qwen3RotaryEmbedding(reference).inv_freq, atol=0, rtol=0)
    assert math.isclose(actual[32].item(), 1 / 3000, rel_tol=1e-6)
    print(f"rope_theta={config.rope_theta} inv_freq[32]={actual[32].item():.12g}")


def check_precision(mode):
    config = Qwen3Config(vocab_size=80, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=32)
    model = Qwen3ForCausalLM(config)
    precision.prepare_training_model(model, mode, "adamw", backward_mode="bf16")
    layer = model.model.layers[0]
    w4a16 = mode == "nvfp4_w4a16"
    if w4a16:
        assert "forward" not in vars(layer.input_layernorm)
        assert "forward" not in vars(layer.post_attention_layernorm)
        swiglu = inspect.getclosurevars(layer.mlp.forward.__func__).nonlocals["apply_swiglu"]
        assert "FusedSwiGLUNVFP4" not in swiglu.__code__.co_names

    proj = layer.self_attn.o_proj
    x = torch.randn(2, 5, 64, requires_grad=True)
    g = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    w = proj.weight.detach()
    qw = precision.quantize_eager(w, "nvfp4", weight=True)
    qa = precision.quantize_eager(x.detach(), "nvfp4", weight=False)
    expected = F.linear(x.bfloat16() if w4a16 else qa, qw)
    out = proj(x)
    assert torch.equal(out, expected)
    assert not torch.equal(F.linear(qa, qw), F.linear(x.bfloat16(), qw))
    assert not torch.equal(qw, w.bfloat16())
    out.backward(g)
    a, dy = x.detach().flatten(0, 1).bfloat16(), g.flatten(0, 1)
    assert torch.equal(x.grad, (dy @ w.bfloat16()).reshape_as(x).float())
    assert torch.equal(proj.weight.grad, (dy.T @ a).float())
    assert not torch.equal(proj.weight.grad, dy.float().T @ a.float())

    with patch.object(precision, "quantize", wraps=precision.quantize) as calls:
        ids = torch.tensor([[1, 2, 3]])
        with patch.object(precision.FusedMultiProjection, "apply",
                          wraps=precision.FusedMultiProjection.apply) as packed_forward:
            model(ids, use_cache=False).logits.sum().backward()
        assert packed_forward.call_count == 1 and packed_forward.call_args.args[5] == "bf16"
        with torch.no_grad():
            model(ids, use_cache=False)
            precision.refresh_quantized_weights(model)
        packed = layer.mlp._fused_gate_up_weight_buf
        expected_gate_up = torch.cat([precision.quantize_eager(p.weight, "nvfp4", weight=True)
                                      for p in (layer.mlp.gate_proj, layer.mlp.up_proj)])
        assert torch.equal(packed, expected_gate_up)
        if w4a16:
            assert calls.call_args_list and all(c.kwargs["weight"] for c in calls.call_args_list)
    print(f"forward={mode} backward=bf16 CPU forward/backward/decode-buffer checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent")
    parser.add_argument("baseline")
    args = parser.parse_args()
    start = time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    check_rope(args.parent, args.baseline)
    for mode in ("nvfp4", "nvfp4_w4a16"):
        check_precision(mode)
    print(f"assertion_time_s={time.monotonic() - start:.3f}")
