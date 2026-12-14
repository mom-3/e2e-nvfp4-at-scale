"""CPU regression for paired KL, including the production worker checkpoint path."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from llm_tokens.chess.attention_ablation import AttentionOptions
from llm_tokens.chess.rl_identity import checkpoint_identity
from verl import DataProto
from verl.trainer.ppo.chess_lag_probe import PairedLagProbe
from verl.workers.local_chess_workers import LocalChessWorkerGroup

PANEL = Path(__file__).resolve().parents[2] / "results/forensics/stage2_policy/50m_nvfp4_lag2_350_nvfp4/contexts.json"


class PeriodicPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.version = torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, attention_mask, position_ids, use_cache):
        assert not self.training and not torch.is_grad_enabled() and not use_cache
        assert attention_mask[:, -6:].all()
        assert torch.equal(position_ids[:, -1], attention_mask.sum(1) - 1)
        p = 0.2 if int(self.version) % 64 < 32 else 0.6
        logits = torch.tensor([p, 1 - p], dtype=torch.float64).log()
        return SimpleNamespace(logits=logits.expand(*input_ids.shape, 2))


def make_worker():
    w = object.__new__(LocalChessWorkerGroup)
    w.config = OmegaConf.create(dict(model=dict(forward_precision="bf16", backward_precision="bf16"),
                                    rollout=dict(policy_lag=64), actor={}, ref={}))
    w.treatment_identity = checkpoint_identity(w.config)
    w.attention_options = w.ref_attention_options = AttentionOptions.from_config(w.config.model)
    w.rollout_precision = "bf16"
    w.rollout = SimpleNamespace(generator=torch.Generator())
    w.validation_rng = w.rollout.generator.get_state()
    w.version, w.lag, w.snapshots = 0, 64, {}
    w.diagnostics = False
    w._sync = lambda: None
    w.model = PeriodicPolicy()
    w.optimizer = torch.optim.SGD(w.model.parameters(), lr=1)
    w.scheduler = torch.optim.lr_scheduler.LambdaLR(w.optimizer, lambda _: 1)

    def update(batch):
        w.model.version.grad = torch.tensor(-1.0)
        w.optimizer.step()
        w.actor.optimizer_updates += 1
        return {}

    w.actor = SimpleNamespace(config=SimpleNamespace(ppo_mini_batch_size=1), update_policy=update)
    w._publish()
    w.lag_probe = PairedLagProbe(PANEL, "cpu")
    w.lag_probe.record(w.model, 0)
    return w


class TestPairedLag(unittest.TestCase):
    def test_worker(self):
        w = make_worker()
        for t in range(1, 601):
            batch = DataProto.from_dict(tensors={"x": torch.ones(1)},
                                        non_tensors={"behavior_version": np.array([max(0, t - 65)])})
            metrics = w.update_actor(batch).meta_info["metrics"]
            self.assertEqual(metrics["actor/learner_version"], [t - 1])
            self.assertTrue(w.model.training)
            self.assertLessEqual(len(w.lag_probe.history), 17)
            if t in (50, 100):
                with tempfile.TemporaryDirectory() as root:
                    path = Path(root) / f"global_step_{t}" / "actor"
                    w.save_checkpoint(path)
                    w = make_worker()
                    w.load_checkpoint(path)
            if t < 64 or t % 4:
                self.assertNotIn("lag_probe/kl64", metrics)
                continue
            p, q = (0.6, 0.2) if t % 64 < 32 else (0.2, 0.6)
            expected = p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
            self.assertEqual(metrics["lag_probe/version"], [t])
            self.assertAlmostEqual(metrics["lag_probe/kl32"][0], expected)
            self.assertAlmostEqual(metrics["lag_probe/kl64"][0], 0)
            self.assertAlmostEqual(metrics["lag_probe/kl64_minus_32"][0], -expected)
            self.assertEqual(metrics["lag_probe/puzzles_kl64_lt_32"], [16])

    def test_bad_resume(self):
        probe = make_worker().lag_probe
        with self.assertRaisesRegex(ValueError, "contexts changed"):
            probe.restore(dict(probe.state_dict(), panel_sha256="other"), 0)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            probe.restore(probe.state_dict(), 4)


if __name__ == "__main__":
    unittest.main()
