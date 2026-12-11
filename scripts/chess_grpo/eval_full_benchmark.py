"""Score a final CUDA chess learner on every puzzle in the B1–B5 benchmark."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess

from omegaconf import OmegaConf, open_dict
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from llm_tokens.chess.attention_ablation import AttentionOptions, install_attention
from llm_tokens.chess.numerics import require_finite
from llm_tokens.chess.projection_precision import prepare_training_model
from llm_tokens.chess.rl_identity import checkpoint_identity, input_sha256, projection_options, treatment_sha256, validate_checkpoint_identity
from llm_tokens.chess.rope import assert_rotary_config
from verl import DataProto
from verl.trainer.main_ppo import create_rl_dataset
from verl.trainer.ppo.chess_diagnostics import TIERS, tier_metrics
from verl.trainer.ppo.reward import load_reward_manager
from verl.utils import hf_tokenizer
from verl.utils.dataset.rl_dataset import collate_fn
from verl.workers.fsdp_workers import ActorRolloutRefWorker
from verl.workers.local_chess_workers import LocalRolloutContext, rollout_forward_precision
from verl.workers.rollout.hf_rollout import CUDATurnRollout


class BenchmarkPolicy:
    """Inference-only adapter for the shared chess turn loop."""

    _is_rollout = True
    generate = ActorRolloutRefWorker._generate_multi_turn_sequences

    def __init__(self, config, tokenizer, model):
        self.config = config
        self.tokenizer = tokenizer
        self.generation_config = model.generation_config
        self.rollout = CUDATurnRollout(model, config.rollout, collect_log_probs=False)
        self.rollout_sharding_manager = LocalRolloutContext()


def benchmark_files(directory):
    for tier in TIERS:
        files = sorted(directory.glob(f"test_{tier}*.parquet"))
        if len(files) != 1:
            raise ValueError(f"Expected one benchmark parquet for {tier}, found {files}")
        yield tier, files[0]


def file_stamp(path):
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def benchmark_puzzle_ids(files):
    order = {}
    seen = set()
    for tier, path in files:
        ids = pq.read_table(path, columns=["extra_info.PuzzleId"]).column(0).to_pylist()
        if not all(isinstance(value, str) and value for value in ids):
            raise ValueError(f"{tier}: missing PuzzleId in the benchmark parquet")
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"{tier}: duplicate PuzzleId across the benchmark")
        order[tier] = ids
        seen.update(ids)
    return order


def puzzle_outcomes(order, groups, samples):
    result = {}
    for tier, ids in order.items():
        rows = []
        for puzzle, draws in zip(ids, groups[tier], strict=True):
            if len(draws) != samples or any(score not in (0, 1) for score in draws):
                raise ValueError(f"{tier}/{puzzle}: invalid saved binary outcomes")
            rows.append({"puzzle_id": puzzle, "outcomes": list(map(int, draws))})
        result[tier] = rows
    return result


def save_progress(path, identity, groups, generator):
    staged = path.with_suffix(".tmp")
    torch.save({"identity": identity, "groups": dict(groups), "rng": generator.get_state()}, staged)
    staged.replace(path)


@torch.no_grad()
def evaluate(config, checkpoint, directory, batch_size, seed, *, sft_export=None, progress_path=None, per_puzzle=False):
    actor_config = config.actor_rollout_ref
    rollout_precision = rollout_forward_precision(actor_config)
    attention = AttentionOptions.from_config(actor_config.model)
    config.custom_reward_function.path = str(Path(__file__).resolve().parents[2] / "rl/verl/reward_function_multiturn.py")
    model_path = str(sft_export) if sft_export is not None else actor_config.model.path
    step, lag = 0, None
    if checkpoint is not None:
        weights = checkpoint / "actor/learner.pt"
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        step = int(checkpoint.name.removeprefix("global_step_"))
        treatment = validate_checkpoint_identity(state, actor_config, expected_step=step)
        lag = state["lag"]
    else:
        treatment = checkpoint_identity(actor_config)
    tokenizer = hf_tokenizer(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32, attn_implementation="sdpa")
    if actor_config.model.get("rope_theta") is not None:
        assert_rotary_config(model, actor_config.model.rope_theta)
    if checkpoint is not None:
        model.load_state_dict(state["model"])
        del state
    learner_sha = input_sha256(weights) if checkpoint is not None and treatment["arm"] is not None else None
    require_finite(model.named_parameters(), step=step, phase="full_benchmark_checkpoint")
    prepare_training_model(model, rollout_precision, "adamw",
                           backward_mode=actor_config.model.get("backward_precision", "fp32"),
                           **projection_options(actor_config.model))
    install_attention(model, attention)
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
    files = list(benchmark_files(directory))
    order = benchmark_puzzle_ids(files) if per_puzzle else {}
    identity = None
    generator = policy.rollout.generator
    if progress_path is not None:
        model_files = [weights] if checkpoint is not None else sorted(
            path for path in sft_export.iterdir() if path.is_file()
        )
        identity = {
            "version": 1, "seed": seed, "batch_size": batch_size, "samples": samples,
            "config": hashlib.sha256(OmegaConf.to_yaml(config).encode()).hexdigest(),
            "input_files": [file_stamp(path) for path in model_files] + [
                file_stamp(path) for _, path in files
            ],
        }
        if learner_sha is not None:
            identity.update(
                version=2, learner_sha256=learner_sha, treatment_sha256=treatment_sha256(treatment),
                input_files={tier: input_sha256(path) for tier, path in files},
                scorer_sha256=input_sha256(Path(config.custom_reward_function.path)),
                code_commit=os.environ.get("CODE_COMMIT"),
            )
        if per_puzzle:
            identity["puzzle_order_sha256"] = hashlib.sha256(json.dumps(order).encode()).hexdigest()
        if progress_path.exists():
            saved = torch.load(progress_path, map_location="cpu", weights_only=True)
            if saved["identity"] != identity:
                raise ValueError(f"Benchmark progress belongs to a different evaluation at {progress_path}")
            groups.update(saved["groups"])
            generator.set_state(saved["rng"])
            print(f"FULL_BENCHMARK_RESUME puzzles={sum(map(len, groups.values()))}", flush=True)

    for tier, path in files:
        dataset = create_rl_dataset(str(path), config.data, tokenizer, None)
        expected = pq.ParquetFile(path).metadata.num_rows
        if expected == 0 or len(dataset) != expected:
            raise ValueError(f"{tier}: expected all {expected} benchmark rows, got {len(dataset)}")
        inputs[tier] = {"file": path.name, "puzzles": expected}
        for index, batch in enumerate(DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)):
            start = index * batch_size
            if per_puzzle:
                batch_ids = [info["PuzzleId"] for info in batch["extra_info"]]
                if batch_ids != order[tier][start:min(start + batch_size, expected)]:
                    raise ValueError(f"{tier}: dataset order differs from parquet at row {start}")
            if min(start + batch_size, expected) <= len(groups[tier]):
                continue
            if start != len(groups[tier]):
                raise ValueError(f"{tier}: progress ends mid-batch")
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
            if progress_path is not None:
                save_progress(progress_path, identity, groups, generator)
        if len(groups[tier]) != expected:
            raise ValueError(f"{tier}: scored {len(groups[tier])} of {expected} puzzles")
        print(f"FULL_BENCHMARK tier={tier} puzzles={expected}", flush=True)
    result = {
        "checkpoint_step": step, "precision": actor_config.model.forward_precision, "lag": lag,
        "rollout_precision": rollout_precision, "attention": attention.record(),
        "loss_mode": treatment["loss_mode"], "backward_precision": treatment["backward_precision"],
        "treatment_identity": treatment, "treatment_sha256": treatment_sha256(treatment),
        "batch_size": batch_size, "response_length": actor_config.rollout.response_length,
        "max_model_len": actor_config.rollout.max_model_len,
        "seed": seed, "samples_per_puzzle": samples, "benchmark": inputs, "metrics": tier_metrics(groups),
    }
    if learner_sha is not None:
        result["learner_sha256"] = learner_sha
    if per_puzzle:
        result["per_puzzle"] = puzzle_outcomes(order, groups, samples)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--sft-export", type=Path, help="Hugging Face model export to score at step 0")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--benchmark-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gcs-output")
    parser.add_argument("--save-progress", action="store_true", help="Resume scoring after each completed benchmark batch")
    parser.add_argument("--per-puzzle", action="store_true", help="Include benchmark puzzle IDs and all eight outcomes")
    parser.add_argument("--step", type=int, help="Expected step (default: 160 for GRPO, 0 for SFT)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    step = args.step if args.step is not None else (0 if args.sft_export is not None else 160)
    if args.checkpoint is not None and args.checkpoint.name != f"global_step_{step}":
        parser.error(f"expected a global_step_{step} checkpoint")
    if args.sft_export is not None and (step != 0 or not (args.sft_export / "config.json").is_file()):
        parser.error("--sft-export requires a Hugging Face export directory at step 0")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    config = OmegaConf.load(args.config)
    OmegaConf.resolve(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_batches = args.save_progress or os.environ.get("GRPO_MODEL_ARCHIVE") == "sft-long.tar"
    progress_path = args.output.with_suffix(".progress.pt") if save_batches else None
    output = evaluate(
        config, args.checkpoint, args.benchmark_dir, args.batch_size, args.seed,
        sft_export=args.sft_export, progress_path=progress_path, per_puzzle=args.per_puzzle,
    )
    staged = args.output.with_suffix(".tmp")
    staged.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    staged.replace(args.output)
    if args.gcs_output:
        subprocess.run(
            ["gcloud", "storage", "cp", "--if-generation-match=0", str(args.output), args.gcs_output], check=True,
        )
    if progress_path is not None:
        progress_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
