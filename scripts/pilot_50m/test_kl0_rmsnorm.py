"""Run with python -m unittest scripts.pilot_50m.test_kl0_rmsnorm."""
import unittest
import torch
from llm_tokens.chess.projection_precision import _stable_bf16_rmsnorm


class SimulatedCuda(torch.Tensor):
    """Exercise shape selection on CPU. Actual CUDA arithmetic has a separate test."""
    @property
    def is_cuda(self):
        return True


class TestKL0RMSNorm(unittest.TestCase):
    def test_geometry(self):
        seen = []
        def forward(x):
            seen.append(tuple(x.shape))
            return x + 1

        stable = _stable_bf16_rmsnorm(forward)
        for width in (128, 512, 96):
            for rows in (0, 1, 13, 15, 16, 17):
                x = torch.zeros(rows, 1, width).as_subclass(SimulatedCuda)
                with torch.no_grad():
                    self.assertTrue(torch.equal(stable(x), x + 1))
                pad = width in (128, 512) and 0 < rows < 16
                self.assertEqual(seen[-1], (16, width) if pad else tuple(x.shape))
                with torch.enable_grad():
                    stable(x)
                self.assertEqual(seen[-1], tuple(x.shape))
        with torch.no_grad():
            stable(torch.ones(13, 1, 512))
        self.assertEqual(seen[-1], (13, 1, 512))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.no_grad()
    def test_cuda_rows(self):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
        rng = torch.Generator(device="cuda").manual_seed(42)
        for width in (128, 512):
            norm = Qwen3RMSNorm(width, eps=1e-6).cuda().bfloat16()
            stable = _stable_bf16_rmsnorm(norm.forward)
            x = torch.randn(24576, width, device="cuda", dtype=torch.bfloat16, generator=rng)
            expected = norm(x)
            for rows in range(1, 17):
                actual = stable(x[:rows, None, :]).squeeze(1)
                self.assertTrue(torch.equal(actual.view(torch.int16), expected[:rows].view(torch.int16)))


if __name__ == "__main__":
    unittest.main()
