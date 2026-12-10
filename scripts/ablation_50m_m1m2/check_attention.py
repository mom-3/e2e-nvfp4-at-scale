"""CPU tests for the Qwen3 training, rollout and benchmark attention treatments."""

from types import SimpleNamespace
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS

from llm_tokens.chess import attention_ablation as aa
from llm_tokens.chess.projection_precision import prepare_training_model

MATH = aa.AttentionOptions("math")
FP64 = aa.AttentionOptions("math", "fp64")
FIXED = aa.AttentionOptions("math", key_extent=2048)


class AttentionChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261210)
        torch.set_num_threads(1)

    def check_operator(self, options, mask_kind, q_len, k_len):
        # Force two independent batch chunks (both the last and first row
        # have different left-padding and masks), exercise checkpointed grads.
        b, h, group, d = 3, 4, 2, 8
        q = torch.randn(b, h, q_len, d, dtype=torch.float32, requires_grad=True)
        k, v = [torch.randn(b, h // group, k_len, d, requires_grad=True) for _ in range(2)]
        causal = mask_kind == "causal"
        valid = torch.arange(k_len)[None, :] <= torch.arange(q_len)[:, None] + k_len - q_len
        mask = None
        if mask_kind in ("bool", "additive"):
            visible = valid[None, None].repeat(b, 1, 1, 1)
            visible[1, :, :, 0] = False
            visible[2, :, :, 1] = False
            mask = visible if mask_kind == "bool" else torch.where(visible, 0.0, -torch.inf)
        elif causal:
            self.assertEqual(q_len, k_len)
        else:
            self.assertEqual(q_len, 1)
        # Independent dense oracle, including scaling and GQA; matrix size
        # for fixed-extent cells is checked separately at the torch boundary.
        dtype = torch.float64 if options.compute_dtype == "fp64" else torch.float32
        q0, k0, v0 = [x.detach().to(dtype).requires_grad_() for x in (q, k, v)]
        scale = 0.375
        scores = (q0 @ k0.repeat_interleave(group, dim=1).transpose(-1, -2)) * scale
        if mask is not None:
            scores = scores.masked_fill(~visible, -torch.inf)
        elif causal:
            scores = scores.masked_fill(~valid, -torch.inf)
        expected = (scores.softmax(-1) @ v0.repeat_interleave(group, dim=1)).transpose(1, 2).float()
        module = SimpleNamespace(num_key_value_groups=group, _chess_attention_options=options)
        real_sdpa = F.scaled_dot_product_attention
        physical_calls = []

        def recording_sdpa(q_, k_, v_, *args, **kwargs):
            self.assertTrue(torch.backends.cuda.math_sdp_enabled())
            self.assertFalse(torch.backends.cuda.flash_sdp_enabled())
            self.assertFalse(torch.backends.cuda.mem_efficient_sdp_enabled())
            self.assertEqual(q_.dtype, dtype)
            self.assertEqual(q_.shape[-2], q_len)
            self.assertEqual(k_.shape, v_.shape)
            self.assertEqual(k_.shape[-2], options.key_extent or k_len)
            self.assertEqual(k_.shape[1], h)
            physical_calls.append(q_.shape[0])
            return real_sdpa(q_, k_, v_, *args, **kwargs)

        with patch.object(aa, "_CHUNK_ELEMENTS", 2 * h * 2048 * max(q_len, d)), \
             patch.object(F, "scaled_dot_product_attention", recording_sdpa):
            actual, _ = aa._dispatch(module, q, k, v, mask, scaling=scale)
            self.assertEqual(physical_calls, [2, 1])
            upstream = torch.randn_like(expected)
            got_grads = torch.autograd.grad((upstream * actual).sum(), (q, k, v))
            self.assertGreater(len(physical_calls), 2)  # score recomputation in backward
        want_grads = torch.autograd.grad((upstream * expected).sum(), (q0, k0, v0))
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=2e-6)
        for got, want in zip(got_grads, want_grads):
            torch.testing.assert_close(got, want.float(), rtol=5e-5, atol=3e-6)

    def test_masks_gqa_arithmetic_gradients(self):
        for opts in (MATH, FP64, FIXED):
            for case in (("causal", 5, 5), ("decode", 1, 6), ("bool", 3, 6), ("additive", 3, 6)):
                with self.subTest(opts=opts, case=case):
                    self.check_operator(opts, *case)

    def test_configuration(self):
        self.assertEqual(aa.AttentionOptions.from_config({}), aa.AttentionOptions())
        self.assertEqual(aa.AttentionOptions.from_config(dict(attn_backend="math", attn_key_extent=2048)), FIXED)
        for cfg in (dict(attn_backend="flash"), dict(attn_key_extent=2048), dict(attn_compute_dtype="fp64"),
                    dict(attn_backend="math", attn_key_extent=127)):
            with self.assertRaises(ValueError):
                aa.AttentionOptions.from_config(cfg)

    def test_bounded_batch_geometry(self):
        self.assertEqual(aa.AttentionOptions().record(), dict(backend="native", compute_dtype="native", key_extent=0))
        with self.assertRaises(ValueError):
            aa.AttentionOptions.from_config(dict(attn_decode_tiling="bounded"))
        for options in (MATH, FP64, FIXED):
            bounded = replace(options, decode_tiling="bounded")
            self.assertEqual(aa.AttentionOptions.from_config(dict(attn_backend="math", attn_decode_tiling="bounded")),
                             replace(MATH, decode_tiling="bounded"))
            self.assertEqual(bounded.record()["decode_tiling"], "bounded")
            for k_len in (65, 257, 1025, 2048):
                args = (8, 1, k_len, 128)
                old = aa._chunk_rows(options, *args, grad_enabled=False, element_bytes=2)
                new = aa._chunk_rows(bounded, *args, grad_enabled=False, element_bytes=2)
                self.assertEqual((old, new), (16, 64 if k_len < 2048 else 32))
                self.assertEqual(aa._chunk_rows(bounded, *args, grad_enabled=True, element_bytes=2), old)
                prefill = (8, 256, k_len, 128)
                self.assertEqual(aa._chunk_rows(bounded, *prefill, grad_enabled=False, element_bytes=2),
                                 aa._chunk_rows(options, *prefill, grad_enabled=False, element_bytes=2))

    def test_live_reference_decode_and_rope(self):
        for opts in (MATH, FP64, FIXED):
            with self.subTest(opts=opts):
                self.check_model(opts)

    def check_model(self, opts):
        cfg = Qwen3Config(
            vocab_size=85, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, rope_theta=1000000,
            max_position_embeddings=2048, attention_dropout=0.0,
        )
        cfg._attn_implementation = "sdpa"
        live, ref = (Qwen3ForCausalLM(cfg) for _ in range(2))
        ref.load_state_dict(live.state_dict())
        for model in (live, ref):
            prepare_training_model(model, "nvfp4", "adamw", backward_mode="bf16")
        ids = torch.tensor([[0, 0, 8, 14, 23, 16, 5], [7, 3, 11, 9, 2, 15, 29]])
        mask = ids.ne(0).long()
        positions = (mask.cumsum(-1)-1).clamp_min(0)
        with torch.no_grad():
            ref_before = ref(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
        aa.install_attention(live, opts)
        aa.install_attention(ref, aa.AttentionOptions())
        self.assertIs(ALL_ATTENTION_FUNCTIONS["sdpa"], aa._dispatch)
        with patch.object(aa, "_math_attention", wraps=aa._math_attention) as calls:
            with torch.no_grad():
                ref_after = ref(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
            torch.testing.assert_close(ref_after, ref_before, rtol=0, atol=0)
            self.assertEqual(calls.call_count, 0)
            dense = live(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
            dense[:, -1].square().sum().backward()
            self.assertTrue(torch.isfinite(live.model.layers[0].self_attn.q_proj.weight.grad).all())
            self.assertGreater(live.model.layers[0].self_attn.q_proj.weight.grad.abs().sum().item(), 0)
            self.assertGreaterEqual(calls.call_count, 2 * cfg.num_hidden_layers)
            calls.reset_mock()
            with torch.no_grad():
                dense_eval = live(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
                pre = live(ids[:, :-1], attention_mask=mask[:, :-1], position_ids=positions[:, :-1], use_cache=True)
                out = live(ids[:, -1:], attention_mask=mask, position_ids=positions[:, -1:],
                           past_key_values=pre.past_key_values, use_cache=True)
            self.assertEqual(calls.call_count, 3 * cfg.num_hidden_layers)
            self.assertEqual(out.past_key_values.get_seq_length(), ids.size(1))  # A13 padding never enters KV cache
            # Neighboring BF16 reductions can differ by a last bit. The FP64 fixture
            # should agree exactly across layouts at all valid decoded target logits.
            if opts == FP64:
                torch.testing.assert_close(out.logits[:, -1], dense_eval[:, -1], atol=2e-6, rtol=2e-6)
            self.assertTrue(torch.isfinite(out.logits).all())


if __name__ == "__main__":
    unittest.main()
