"""Single-host PyTorch/XLA worker group for chess GRPO."""

import numpy as np

from llm_tokens.chess.projection_precision import configure_xla
from verl.workers.local_chess_workers import LocalChessWorkerGroup
from verl.workers.rollout.hf_rollout import XLATurnRollout


class XLAWorkerGroup(LocalChessWorkerGroup):
    checkpoint_name = "xla.pt"
    attention_backend = "eager"

    def __init__(self, config, tokenizer):
        import torch_xla
        from torch_xla import runtime
        from torch_xla.distributed.spmd import Mesh

        runtime.use_spmd()
        configure_xla()
        count = runtime.global_runtime_device_count()
        if count != 4:
            raise ValueError(f"Expected a four-device XLA slice, found {count}")
        self.xla = torch_xla
        mesh = Mesh(np.arange(count), (count,), ("data",))
        super().__init__(config, tokenizer, device=torch_xla.device(), device_count=count, mesh=mesh)

    def _rollout(self, model, config, mesh):
        return XLATurnRollout(model, config, mesh)

    def _sync(self):
        self.xla.sync()
