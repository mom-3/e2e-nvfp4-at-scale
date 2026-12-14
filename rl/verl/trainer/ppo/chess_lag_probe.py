"""Compare two policy ages on the same learner trajectory and teacher-forced inputs."""

import hashlib
import json
from pathlib import Path

import torch


class PairedLagProbe:
    """Store full-forward log probabilities every four updates, never swap weights."""

    stride = 4
    positions = 6

    def __init__(self, path, device):
        raw = Path(path).read_bytes()
        self.panel_hash = hashlib.sha256(raw).hexdigest()
        panel = json.loads(raw)
        if len(panel) != 16 or len({r["puzzle"] for r in panel}) != 16:
            raise ValueError("Expected 16 distinct chess probe contexts")
        ids = [r["input_ids"] for r in panel]
        if min(map(len, ids)) < self.positions:
            raise ValueError("Probe would score padding")
        width = max(map(len, ids))
        tokens = torch.tensor([[0] * (width - len(row)) + row for row in ids])
        mask = torch.arange(width)[None, :] >= width - torch.tensor(list(map(len, ids)))[:, None]
        self.inputs = dict(input_ids=tokens.to(device), attention_mask=mask.long().to(device),
                           position_ids=(mask.long().cumsum(1) - 1).clamp_min(0).to(device))
        self.history = {}

    @torch.no_grad()
    def record(self, model, version):
        if version % self.stride:
            return {}
        training = model.training
        try:
            model.eval()
            logits = model(**self.inputs, use_cache=False).logits[:, -self.positions:]
            logp = logits.detach().to(device="cpu", dtype=torch.float64).log_softmax(-1)
        finally:
            model.train(training)
        if not torch.isfinite(logp).all():
            raise ValueError(f"Nonfinite chess probe at version {version}")
        self.history[version] = logp
        self.history.pop(version - 64 - self.stride, None)
        if version - 64 not in self.history:
            return {}
        # Mean over six positions per puzzle. Each KL sums the full vocabulary.
        def divergence(age):
            old = self.history[version - age]
            return (old.exp() * (old - logp)).sum(-1).mean(-1)

        short, long = divergence(32), divergence(64)
        return {
            "lag_probe/version": [version],
            "lag_probe/kl32": [short.mean().item()],
            "lag_probe/kl64": [long.mean().item()],
            "lag_probe/kl64_minus_32": [(long - short).mean().item()],
            "lag_probe/puzzles_kl64_lt_32": [(long < short).sum().item()],
        }

    def state_dict(self):
        return {"panel_sha256": self.panel_hash, "history": dict(self.history)}

    def restore(self, saved, version):
        if saved["panel_sha256"] != self.panel_hash:
            raise ValueError("Chess lag probe contexts changed on resume")
        history = saved["history"]
        last = version - version % self.stride
        if set(history) != set(range(max(0, last - 64), last + 1, self.stride)):
            raise ValueError("Incomplete chess lag probe history")
        shape = next(iter(self.history.values())).shape
        if any(t.dtype != torch.float64 or t.shape != shape or not torch.isfinite(t).all() for t in history.values()):
            raise ValueError("Invalid chess lag probe distributions")
        self.history = dict(history)
