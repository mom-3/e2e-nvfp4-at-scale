"""CPU tests for decoded backward operands, exact activation scale selection and step-zero logits."""

import argparse
import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from llm_tokens.chess import projection_precision as precision


def assert_bits(left, right):
    assert left.shape == right.shape and left.dtype == right.dtype
    assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


def expected_activations(values):
    # Independent oracle: PyTorch's E4M3FN cast and an exhaustive E2M1 nearest-neighbor search.
    # Present the even codes first so argmin implements ties-to-even.
    code_order = [0.0, 1.0, 2.0, 4.0, 0.5, 1.5, 3.0, 6.0]
    levels = torch.tensor(code_order)
    blocks = values.float().unflatten(-1, (-1, 16))
    outer = (blocks.abs().amax((-2, -1), keepdim=True) / 2688).clamp_min(torch.finfo(torch.float32).tiny)
    target = blocks / outer
    candidates = []
    for bound in (6, 4):
        scale = (target.abs().amax(-1, keepdim=True) / bound).clamp_max(448).to(torch.float8_e4m3fn).float()
        norm = target / torch.where(scale == 0, 1.0, scale)
        nearest = (norm.abs().unsqueeze(-1) - levels).abs().argmin(-1)
        candidates.append(levels[nearest].copysign(target) * scale * outer)
    six, four = candidates
    error6 = (six - blocks).abs().sum(-1, dtype=torch.float64, keepdim=True)
    error4 = (four - blocks).abs().sum(-1, dtype=torch.float64, keepdim=True)
    selected = torch.where(error4 < error6, four, six).flatten(-2).bfloat16()
    return selected, six.flatten(-2).bfloat16(), error4, error6


def check_four_over_six():
    # Token max 2688 makes outer scale 1. The four 16-wide blocks anchor the scale,
    # favor 4, favor 6, and have equal errors with visibly different reconstructions.
    row = [2688.0] + [0.0] * 15 + [24.0] + [9.0] * 15 + [24.0] + [8.0] * 15 + [24.0, 8.0, 9.0] + [-0.0] * 13
    x = torch.tensor(row)
    inputs = torch.stack([x, -x * 0.03125, torch.zeros_like(x), torch.randn_like(x)])
    expected, original, error4, error6 = expected_activations(inputs)
    assert error4[0, 1] < error6[0, 1] and error6[0, 2] < error4[0, 2]
    assert error4[0, 3] == error6[0, 3] and expected[0, 50] == 8
    assert_bits(precision.quantize(inputs, "nvfp4_act_4over6", weight=False), expected)
    assert_bits(precision.quantize(inputs, "nvfp4", weight=False), original)
    assert not torch.equal(expected, original)
    for row, want in zip(inputs, expected):
        assert_bits(precision.quantize(row[None], "nvfp4_act_4over6", weight=False), want[None])
    assert_bits(precision.quantize(inputs.view(2, 2, 64), "nvfp4_act_4over6", weight=False), expected.view(2, 2, 64))
    # Noncontiguous token rows, including a gap between channels.
    strided = inputs.repeat_interleave(2, dim=-1)[:, ::2]
    assert_bits(precision.quantize(strided, "nvfp4_act_4over6", weight=False), expected)


def small_model():
    config = Qwen3Config(vocab_size=85, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, rope_theta=1_000_000)
    config._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(config).eval()


def check_gradients(decoded, four_over_six):
    model = small_model()
    precision.prepare_training_model(model, "nvfp4", "adamw", "bf16",
                                     decoded_backward=decoded, act_four_over_six=four_over_six)
    block = model.model.layers[0]
    x = torch.randn(2, 3, 64, requires_grad=True)
    dy = torch.randn_like(x, dtype=torch.bfloat16)
    flat_dy = dy.flatten(0, 1)
    act4, act6, *_ = expected_activations(x.detach())
    qx = act4 if four_over_six else act6
    assert not torch.equal(act4, act6)
    proj = block.self_attn.q_proj
    qw = precision.quantize_eager(proj.weight.detach(), "nvfp4", weight=True)
    assert not torch.equal(qw, proj.weight.bfloat16())
    out = proj(x)
    assert_bits(out, F.linear(qx, qw))
    out.backward(dy)
    bwd_x = qx if decoded else x.detach().bfloat16()
    bwd_w = qw if decoded else proj.weight.detach().bfloat16()
    assert_bits(x.grad, (flat_dy @ bwd_w).reshape_as(x).float())
    assert_bits(proj.weight.grad, (flat_dy.T @ bwd_x.flatten(0, 1)).float())

    # Exercise the actual packed gate/up dispatch through its normal module entrance.
    # An independent STE projection oracle for each stage keeps the BF16 dX of
    # the single packed GEMM (separate gate/up dX GEMMs would round differently).
    x = x.detach().bfloat16().requires_grad_()
    mlp = block.mlp
    gate_up = (mlp.gate_proj.weight, mlp.up_proj.weight)
    grouped_w = torch.cat([precision.quantize_eager(w.detach(), "nvfp4", weight=True) for w in gate_up])
    grouped_bwd_w = grouped_w if decoded else torch.cat([w.detach().bfloat16() for w in gate_up])
    wd = precision.quantize_eager(mlp.down_proj.weight.detach(), "nvfp4", weight=True)
    wd_bwd = wd if decoded else mlp.down_proj.weight.detach().bfloat16()
    qx = expected_activations(x.detach())[0 if four_over_six else 1]
    packed = F.linear(qx, grouped_w).detach().requires_grad_()
    gate, up = packed.chunk(2, dim=-1)
    inner = mlp.act_fn(gate) * up
    q_inner = expected_activations(inner.detach())[0 if four_over_six else 1]
    out = mlp(x)
    assert_bits(out, F.linear(q_inner, wd))
    out.backward(dy)
    inner.backward((flat_dy @ wd_bwd).reshape_as(inner))
    gp = packed.grad.flatten(0, 1)
    assert_bits(x.grad, (gp @ grouped_bwd_w).reshape_as(x))
    bwd_input = qx if decoded else x.detach()
    want_grouped_dw = (gp.T @ bwd_input.flatten(0, 1)).float()
    assert_bits(torch.cat([w.grad for w in gate_up]), want_grouped_dw)
    bwd_inner = q_inner if decoded else inner.detach()
    assert_bits(mlp.down_proj.weight.grad, (flat_dy.T @ bwd_inner.flatten(0, 1)).float())


def policy_scores(model, decoded):
    precision.prepare_training_model(model, "nvfp4", "adamw", "bf16", decoded_backward=decoded)
    ids = torch.tensor([[3, 11, 17, 5, 84, 2], [7, 13, 63, 4, 84, 3]])
    with torch.enable_grad():
        learner = model(ids, use_cache=False).logits.detach()
    with torch.inference_mode():
        rollout = model(ids, use_cache=False).logits
        prefill = model(ids[:, :-1], use_cache=True)
        decode = model(ids[:, -1:], past_key_values=prefill.past_key_values, use_cache=True).logits
    return learner, rollout, prefill.logits, decode


def check_checkpoint(checkpoint):
    if checkpoint is None:
        model = small_model()
        make = lambda: copy.deepcopy(model)
    else:
        def make():
            model = Qwen3ForCausalLM.from_pretrained(checkpoint, local_files_only=True, attn_implementation="sdpa").eval()
            assert model.config.rope_theta == 1_000_000 and model.config.num_hidden_layers == 12
            assert all(p.device.type == "cpu" for p in model.parameters())
            return model

    a00 = policy_scores(make(), False)
    t01 = policy_scores(make(), True)
    for left, right in zip(a00, t01):
        assert torch.isfinite(left).all()
        assert_bits(left, right)
    print(f"A00/T01 bit-identical step-zero logits in grad-enabled dense, no-grad dense, prefill and cached decode: {checkpoint or 'tiny fixture'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Extracted clean SFT Hugging Face directory")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    check_four_over_six()
    for decoded in (False, True):
        for four_over_six in (False, True):
            check_gradients(decoded, four_over_six)
    check_checkpoint(args.checkpoint)
    print("CPU activation MAE selection, activation-only weights and decoded/stock BF16 gradient oracles passed")
