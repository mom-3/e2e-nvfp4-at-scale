"""Score a final CUDA chess learner on every puzzle in the B1–B5 benchmark."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

from omegaconf import OmegaConf, open_dict
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from llm_tokens.chess.numerics import require_finite
from llm_tokens.chess.projection_precision import prepare_training_model
from verl import DataProto
from verl.trainer.main_ppo import create_rl_dataset
from verl.trainer.ppo.chess_diagnostics import TIERS, tier_metrics
from verl.trainer.ppo.reward import load_reward_manager
from verl.utils import hf_tokenizer
from verl.utils.dataset.rl_dataset import collate_fn
from verl.workers.fsdp_workers import ActorRolloutRefWorker
from verl.workers.local_chess_workers import LocalRolloutContext
from verl.workers.rollout.hf_rollout import CUDATurnRollout


class BenchmarkPolicy:
    """Inference-only adapter for the shared chess turn loop."""

    _is_rollout = True
    generate = ActorRolloutRefWorker._generate_multi_turn_sequences

    def __init__(self, config, tokenizer, model):
        self.config = config
        self.tokenizer = tokenizer
        self.generation_config = model.generation_config
        self.rollout = CUDATurnRollout(model, config.rollout)
        self.rollout_sharding_manager = LocalRolloutContext()


def benchmark_files(directory):
    for tier in TIERS:
        files = sorted(directory.glob(f"test_{tier}*.parquet"))
        if len(files) != 1:
            raise ValueError(f"Expected one benchmark parquet for {tier}, found {files}")
        yield tier, files[0]


@torch.no_grad()
def evaluate(config, checkpoint, directory, batch_size, seed):
    actor_config = config.actor_rollout_ref
    config.custom_reward_function.path = str(Path(__file__).resolve().parents[2] / "rl/verl/reward_function_multiturn.py")
    model_path = actor_config.model.path
    state = torch.load(checkpoint / "actor/learner.pt", map_location="cpu", weights_only=True, mmap=True)
    step = int(checkpoint.name.removeprefix("global_step_"))
    if state["version"] != step or state["precision"] != actor_config.model.forward_precision:
        raise ValueError("Checkpoint step or precision differs from the evaluation configuration")

    tokenizer = hf_tokenizer(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32, attn_implementation="sdpa")
    model.load_state_dict(state["model"])
    lag = state["lag"]
    del state
    require_finite(model.named_parameters(), step=step, phase="full_benchmark_checkpoint")
    prepare_training_model(model, actor_config.model.forward_precision, "adamw")
    model.to("cuda").eval()
    actor_config.rollout.calculate_log_probs = False
    actor_config.rollout.seed = seed
    policy = BenchmarkPolicy(actor_config, tokenizer, model)
    reward = load_reward_manager(config, tokenizer, num_examine=0, **config.reward_model.get("reward_kwargs", {}))

    # Keep the rollout context and budget, while allowing longer prompts than the training filter.
    with open_dict(config.data):
        config.data.pop("benchmark_exclude_files", None)
        config.data.filter_overlong_prompts = False
        config.data.truncation = "error"
        config.data.max_prompt_length = actor_config.rollout.max_model_len - actor_config.rollout.response_length

    groups = defaultdict(list)
    inputs = {}
    samples = 8
    for tier, path in benchmark_files(directory):
        dataset = create_rl_dataset(str(path), config.data, tokenizer, None)
        expected = pq.ParquetFile(path).metadata.num_rows
        if expected == 0 or len(dataset) != expected:
            raise ValueError(f"{tier}: expected all {expected} benchmark rows, got {len(dataset)}")
        inputs[tier] = {"file": path.name, "puzzles": expected}
        for batch in DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn):
            data = DataProto.from_single_dict(batch).repeat(repeat_times=samples, interleave=True)
            metadata_keys = [key for key in ("raw_prompt_ids", "env_replies") if key in data.non_tensor_batch]
            prompts = data.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=metadata_keys,
            )
            prompts.meta_info.update(validate=True, do_sample=True)
            data = data.union(policy.generate(prompts))
            data.meta_info["validate"] = True
            scores = reward(data, return_dict=True)["reward_tensor"].sum(-1).cpu()
            if not ((scores == 0) | (scores == 1)).all():
                raise ValueError(f"{tier}: expected binary puzzle rewards")
            groups[tier].extend(scores.reshape(-1, samples).tolist())
        if len(groups[tier]) != expected:
            raise ValueError(f"{tier}: scored {len(groups[tier])} of {expected} puzzles")
        print(f"FULL_BENCHMARK tier={tier} puzzles={expected}", flush=True)
    return {
        "checkpoint_step": step, "precision": actor_config.model.forward_precision, "lag": lag,
        "seed": seed, "samples_per_puzzle": samples, "benchmark": inputs, "metrics": tier_metrics(groups),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--benchmark-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gcs-output")
    parser.add_argument("--step", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.checkpoint.name != f"global_step_{args.step}":
        parser.error(f"expected a global_step_{args.step} checkpoint")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    config = OmegaConf.load(args.config)
    OmegaConf.resolve(config)
    output = evaluate(config, args.checkpoint, args.benchmark_dir, args.batch_size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = args.output.with_suffix(".tmp")
    staged.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    staged.replace(args.output)
    if args.gcs_output:
        subprocess.run(
            ["gcloud", "storage", "cp", "--if-generation-match=0", str(args.output), args.gcs_output], check=True,
        )


if __name__ == "__main__":
    main()
