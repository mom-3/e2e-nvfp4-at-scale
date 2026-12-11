"""Run one local A100 profiling window from the arm's resolved config and local inputs."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
import verl
from verl.trainer.main_ppo import run_ppo
from verl.utils.tracking import Tracking


def capture_update(stack, path):
    """Expensive verification-only hooks. All hashes are made from original tensor words."""
    from torch.utils._pytree import tree_map
    from verl.workers.local_chess_workers import LocalChessWorkerGroup
    from trace_segments import bits

    def digest(tree):
        return tree_map(lambda x: bits(x) if torch.is_tensor(x) else x, tree)

    original_update = LocalChessWorkerGroup.update_actor
    original_clip = torch.nn.utils.clip_grad_norm_

    def update(worker, data):
        parameters = dict(worker.model.named_parameters())
        record = dict(inputs=digest(dict(data.batch.items())),
                      behavior_versions=data.non_tensor_batch["behavior_version"].tolist(),
                      microbatches=[])
        micro = worker.actor._forward_micro_batch

        def forward(*args, **kwargs):
            result = micro(*args, **kwargs)
            record["microbatches"].append(digest(result))
            return result

        def grads():
            return digest({name: p.grad for name, p in parameters.items()})

        def clip(*args, **kwargs):
            record["grad_before_clip"] = grads()
            norm = original_clip(*args, **kwargs)
            record["grad_after_clip"] = grads()
            return norm

        with patch.object(worker.actor, "_forward_micro_batch", forward), patch.object(torch.nn.utils, "clip_grad_norm_", clip):
            result = original_update(worker, data)
        assert "grad_after_clip" in record and record["microbatches"]
        record.update(model=digest(worker.model.state_dict()), optimizer=digest(worker.optimizer.state_dict()),
                      scheduler=digest(worker.scheduler.state_dict()), ring=digest(worker.snapshots),
                      version=worker.version, behavior_loaded=worker._loaded_behavior_version, lag=worker.lag,
                      rollout_rng=bits(worker.rollout.generator.get_state()), validation_rng=bits(worker.validation_rng),
                      cpu_rng=bits(torch.get_rng_state()), cuda_rng=bits(torch.cuda.get_rng_state()))
        path.write_text(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        return result

    stack.enter_context(patch.object(LocalChessWorkerGroup, "update_actor", update))


def main(args):
    cfg = OmegaConf.load(args.config)
    assert cfg.trainer.local_chess and cfg.trainer.device == "cuda"
    assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name()
    assert not cfg.reward_model.enable and cfg.trainer.default_hdfs_dir is None
    assert cfg.actor_rollout_ref.model.forward_precision in ("bf16", "nvfp4")
    assert cfg.data.train_batch_size == 16 and cfg.actor_rollout_ref.rollout.n == 8
    # Only locations change. Keep all benchmark exclusions and their order.
    def relocate(value):
        return str(args.data.resolve() / value.split("/data/data/")[1])

    cfg.data.train_files = relocate(cfg.data.train_files)
    cfg.data.val_files = [relocate(p) for p in cfg.data.val_files]
    cfg.data.benchmark_exclude_files = [relocate(p) for p in cfg.data.benchmark_exclude_files]
    cfg.actor_rollout_ref.model.path = str(args.model.resolve())
    cfg.custom_reward_function.path = str(Path(verl.__file__).resolve().with_name("reward_function_multiturn.py"))
    args.out.mkdir(parents=True, exist_ok=False)
    cfg.trainer.default_local_dir = str(args.out.resolve())
    cfg.trainer.chess_diagnostics_jsonl = str(args.out.resolve() / "metrics.jsonl")
    if cfg.actor_rollout_ref.actor.get("chess_snapshot_dir"):
        cfg.actor_rollout_ref.actor.chess_snapshot_dir = str(args.out.resolve() / "forensics")
    cfg.trainer.resume_mode = "disable"
    cfg.trainer.logger = ["console"]
    cfg.trainer.val_before_train = args.phase == "validation"
    OmegaConf.save(cfg, args.out / "replay.yaml", resolve=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    original = Tracking.log

    class Done(Exception):
        pass

    def finish(logger, data, step, backend=None):
        result = original(logger, data, step, backend)
        if step == (0 if args.phase == "validation" else 1):
            semantic = {k: float(v) for k, v in data.items() if k.startswith(
                ("actor/", "rollout_corr/", "critic/", "response_length/", "training/", "val-")
            )}
            (args.out / "diagnostics.json").write_text(json.dumps(semantic, sort_keys=True, allow_nan=False) + "\n")
            raise Done
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(Tracking, "log", finish))
        if args.hash_update:
            capture_update(stack, args.out / "update.json")
        try:
            run_ppo(cfg)
        except Done:
            return
    raise RuntimeError("Missing expected profiling window")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--hash-update", action="store_true", help="Hash training inputs, gradients and full output state")
    parser.add_argument("--phase", choices=("train", "validation"), default="train")
    main(parser.parse_args())
