"""Single-GPU CUDA worker for the fixed-lag chess experiment."""

import torch

from verl.workers.local_chess_workers import LocalChessWorkerGroup
from verl.workers.rollout.hf_rollout import CUDATurnRollout


class CUDAChessWorkerGroup(LocalChessWorkerGroup):
    def __init__(self, config, tokenizer):
        torch.cuda.set_device(0)
        super().__init__(config, tokenizer, device=torch.device("cuda", 0))

    def _rollout(self, model, config, mesh):
        return CUDATurnRollout(model, config)

    def _sync(self):
        torch.cuda.synchronize(self.device)
