"""Run one fresh-process phase of the A100 parity and throughput canary."""

import argparse
import functools
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from omegaconf import OmegaConf


def write_json(path, data):
    staged = path.with_suffix(".partial")
    staged.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    staged.replace(path)


def tensor_hash(value):
    value = value.detach().contiguous().cpu()
    digest = hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    return [str(value.dtype), list(value.shape), digest]


def trace_memory_windows(path):
    """Partition allocator high-water marks without losing the whole-process peak."""
    from verl.workers.local_chess_workers import LocalChessWorkerGroup
    from verl.workers.rollout.hf_rollout import CUDATurnRollout

    cumulative = {"allocated": 0, "reserved": 0}
    def read():
        stats = torch.cuda.memory_stats()
        record = {
            key: stats.get(f"{name}.all.{scope}", 0)
            for key, name, scope in (
                ("allocated", "allocated_bytes", "current"), ("reserved", "reserved_bytes", "current"),
                ("peak_allocated", "allocated_bytes", "peak"), ("peak_reserved", "reserved_bytes", "peak"),
                ("inactive_split", "inactive_split_bytes", "current"),
            )
        }
        for key in cumulative:
            cumulative[key] = max(cumulative[key], record["peak_" + key])
        return record

    def wrap(owner, name):
        original = getattr(owner, name)
        @functools.wraps(original)
        def capture(self, *args, **kwargs):
            before = read()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            try:
                return original(self, *args, **kwargs)
            finally:
                after = read()
                row = {"operation": name, "before": before, "after": after,
                       "host_elapsed_s": time.perf_counter() - started}
                if "input_ids" in kwargs:
                    row["input_shape"] = list(kwargs["input_ids"].shape)
                    row["max_tokens"] = kwargs["max_tokens"]
                    row["need_scores"] = kwargs["need_scores"]
                with path.open("a") as out:
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
        setattr(owner, name, capture)
    wrap(CUDATurnRollout, "_generate_hf")
    for name in ("compute_log_prob", "compute_ref_log_prob", "update_actor"):
        wrap(LocalChessWorkerGroup, name)
    return cumulative


def trace_rollouts(path):
    from verl.workers.rollout.hf_rollout import CUDATurnRollout

    original = CUDATurnRollout._generate_hf
    overhead = {"seconds": 0.0, "calls": 0}

    @functools.wraps(original)
    def record(self, **kwargs):
        result = original(self, **kwargs)
        began = time.perf_counter()
        # All result fields are already on the CPU at this point in production.
        row = {key: tensor_hash(x) for key, x in sorted(result.batch.items())}
        row["rng"] = tensor_hash(self.generator.get_state())
        row["input_shape"] = list(kwargs["input_ids"].shape)
        with path.open("a") as out:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
        overhead["seconds"] += time.perf_counter() - began
        overhead["calls"] += 1
        return result

    CUDATurnRollout._generate_hf = record
    return overhead


@torch.no_grad()
def probe(config, model_dir, data_dir, output):
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
    from llm_tokens.chess.projection_precision import prepare_training_model
    from llm_tokens.chess.rope import assert_rotary_config
    from verl.workers.fsdp_workers import _build_dataproto
    from verl.workers.rollout.hf_rollout import CUDATurnRollout

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    assert_rotary_config(model, 1_000_000)
    prepare_training_model(model, "nvfp4", "adamw", backward_mode="bf16")
    model.cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    engine = CUDATurnRollout(model, config.actor_rollout_ref.rollout)
    raw = pq.read_table(data_dir / "test_B1.parquet", columns=["prompt"]).column(0).to_pylist()
    prompts = [tokenizer.encode(x, add_special_tokens=False) for x in raw]

    # Count the actual optional kernel calls. Model hooks on q/k/v would disable the fused path.
    active = {}
    for switch, module_name, function_name in (
        ("MASK", "llm_tokens.chess.rollout_mask", "padded_mask"),
        ("ROPE", "llm_tokens.chess.triton_rope", "paired_rotary"),
    ):
        if os.environ.get(f"CHESS_BITEXACT_{switch}") != "1":
            continue
        owner = importlib.import_module(module_name)
        kernel = getattr(owner, function_name)
        active[switch] = {}
        def count(*args, operation=kernel, feature=switch, **kwargs):
            length = (args[1].numel() if feature == "MASK" else args[0].size(2))
            counts = active[feature].setdefault(name, {"prefill": 0, "decode": 0})
            counts["decode" if length == 1 else "prefill"] += 1
            return operation(*args, **kwargs)
        setattr(owner, function_name, count)
    samples = []
    for name, rows, budget, scores, force in [
        ("native-train", [x for x in prompts[:16] for _ in range(8)], 5, True, False),
        ("native-eval-wide", [x for x in prompts[192:224] for _ in range(8)], 4, False, False),
        ("native-growth", prompts[:4], 134, True, True),
        ("native-tail", prompts[:1], 1, False, False),
    ]:
        width = max(map(len, rows))
        pad = model.generation_config.pad_token_id
        if pad is None:
            pad = tokenizer.bos_token_id
        eos = model.generation_config.eos_token_id
        stop = [eos, tokenizer.convert_tokens_to_ids(tokenizer.env_token)]
        prompts_batch = _build_dataproto(rows, pad, eos, torch.device("cpu"))
        prompts_batch.meta_info.update(validate=not scores, collect_full_log_probs=scores)
        raw_scores = []
        transformed = []

        def capture_head(module, inputs, output):
            raw_scores.append(tensor_hash(output))

        class Capture:
            def __call__(self, input_ids, logits):
                if force:
                    # Keep at least one lane alive through the first slab growth.
                    logits = logits.clone()
                    logits[-1, stop] = -torch.inf
                    if input_ids.shape[-1] == width:
                        logits[0] = -torch.inf
                        logits[0, stop[0]] = 0
                transformed.append(tensor_hash(logits))
                return logits

        original = model.generate
        def with_capture(**kwargs):
            expected_cache = os.getenv("CHESS_BITEXACT_KV") == "1"
            expected_mask = os.getenv("CHESS_BITEXACT_MASK") == "1"
            cache = kwargs.get("past_key_values")
            assert (type(cache).__name__ == "_TurnDynamicCache") == expected_cache, "cache switch did not activate"
            assert hasattr(cache, "_chess_left_padding") == expected_mask, "mask switch did not activate"
            expected_dict = scores or os.getenv("CHESS_BITEXACT_EVAL_RETURN") != "1"
            assert kwargs["return_dict_in_generate"] == expected_dict, "score-free return switch did not activate"
            return original(**kwargs, logits_processor=LogitsProcessorList([Capture()]))

        model.generate = with_capture
        hook = model.lm_head.register_forward_hook(capture_head)
        try:
            result = engine.generate_sequences(prompts_batch, stop_token_ids=stop, max_tokens=budget, n=1)
        finally:
            hook.remove()
            model.generate = original
        if force:
            assert len(raw_scores) == budget
        samples.append(dict(case=name, rows=len(rows), width=width, raw_scores=raw_scores,
                            transformed=transformed, output={k: tensor_hash(v) for k,v in result.batch.items()},
                            rng=tensor_hash(engine.generator.get_state())))
    write_json(output / "dispatch.json", active)
    for switch, cases in active.items():
        for case in ("native-train", "native-eval-wide", "native-growth"):
            assert cases.get(case, {}).get("prefill", 0) and cases[case]["decode"], (switch, case, cases)
    return samples


def train(config, output, steps):
    from verl.trainer.main_ppo import run_ppo
    from verl.utils.tracking import Tracking

    config.trainer.default_local_dir = str(output / "checkpoint")
    config.trainer.chess_diagnostics_jsonl = str(output / "metrics.jsonl")
    config.trainer.total_training_steps = steps
    config.trainer.resume_mode = "disable"
    config.trainer.val_before_train = False
    config.trainer.test_freq = -1
    config.trainer.save_freq = steps
    assert config.actor_rollout_ref.actor.optim.warmup_style == "constant"
    original = Tracking.log
    timings = []

    def record(self, data, step, backend=None):
        if "timing_s/step" in data:
            timings.append({key: float(data[key]) for key in
                            ("timing_s/step", "timing_s/gen", "timing_s/update_actor",
                             "rollout_corr/policy_tokens", "perf/total_num_tokens")})
            timings[-1]["step"] = int(step)
            timings[-1]["save_checkpoint"] = float(data.get("timing_s/save_checkpoint", 0.0))
            write_json(output / "steps.json", timings)
        return original(self, data, step, backend)

    Tracking.log = record
    run_ppo(config)
    assert [s["step"] for s in timings] == list(range(1, steps + 1))
    ckpt = output / "checkpoint" / f"global_step_{steps}" / "actor" / "learner.pt"
    state = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)

    def digest_tree(obj):
        if isinstance(obj, torch.Tensor):
            return tensor_hash(obj)
        if isinstance(obj, dict):
            return {str(k): digest_tree(v) for k, v in obj.items()}
        if isinstance(obj, (list,tuple)):
            return [digest_tree(v) for v in obj]
        return obj

    return {key: digest_tree(state[key]) for key in (
        "version", "model", "optimizer", "scheduler", "rollout_rng", "validation_rng", "treatment_identity"
    )}


def evaluate(config, output, checkpoint, benchmark):
    repo = Path(os.environ["PERF_REPO"])
    spec = importlib.util.spec_from_file_location("perf_terminal", repo / "scripts/chess_grpo/eval_full_benchmark.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    loader = evaluator.DataLoader
    timings = []
    target = int(os.environ.get("PERF_EVAL_BATCHES", "48"))
    class StopTimedReplay(Exception):
        pass

    # Time complete batches including local CPU reward and progress serialization.
    class TimedLoader(loader):
        def __iter__(self):
            for batch in super().__iter__():
                torch.cuda.synchronize()
                start = time.perf_counter()
                yield batch
                torch.cuda.synchronize()
                timings.append(time.perf_counter() - start)
                write_json(output / "batches.json", timings)
                if len(timings) == target and target < 48:
                    raise StopTimedReplay

    evaluator.DataLoader = TimedLoader
    progress = output / "progress.pt"
    try:
        result = evaluator.evaluate(config, checkpoint, benchmark, 32, 42, per_puzzle=True, progress_path=progress)
    except StopTimedReplay:
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        order = evaluator.benchmark_puzzle_ids(list(evaluator.benchmark_files(benchmark)))
        groups = saved["groups"]
        order = {tier: order[tier][:len(rows)] for tier, rows in groups.items() if rows}
        assert len(timings) == target
        return dict(per_puzzle=evaluator.puzzle_outcomes(order, groups, 8),
                    rng=tensor_hash(saved["rng"]), eval_batches=target)

    assert len(timings) == 48 and sum(len(x) for x in result["per_puzzle"].values()) == 1484
    # Independent torch.save containers can differ while the entire tensor state matches.
    result.pop("learner_sha256", None)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("probe", "train", "eval"))
    p.add_argument("output", type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--steps", type=int, default=4)
    args = p.parse_args()
    deterministic = os.environ.get("PERF_DETERMINISTIC") == "1"
    if deterministic:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before the deterministic run")
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name()
    assert 39 * 2**30 < torch.cuda.get_device_properties(0).total_memory < 41 * 2**30
    config = OmegaConf.load(args.config)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    started = time.perf_counter()
    trace_cost = None
    peak = {"allocated": 0, "reserved": 0}
    if os.environ.get("PERF_MEMORY_WINDOWS") == "1":
        peak = trace_memory_windows(output / "memory_windows.jsonl")
    try:
        if args.phase == "probe":
            result = probe(config, args.model, args.data, output)
        else:
            if os.environ.get("PERF_CAPTURE_SEGMENTS", "1") == "1":
                trace_cost = trace_rollouts(output / "segments.jsonl")
            if args.phase == "train":
                result = train(config, output, args.steps)
            else:
                from llm_tokens.chess.rl_identity import input_sha256
                default = output.parent / "train" / "checkpoint" / f"global_step_{args.steps}"
                checkpoint = Path(os.environ.get("PERF_EVAL_CHECKPOINT", default))
                source_hash = input_sha256(checkpoint / "actor" / "learner.pt")
                result = evaluate(config, output, checkpoint, args.data)
                if "PERF_EVAL_CHECKPOINT" in os.environ:
                    result["shared_checkpoint_sha256"] = source_hash
                write_json(output / "eval_input.json", dict(checkpoint=str(checkpoint), sha256=source_hash))
        torch.cuda.synchronize()
        write_json(output / "result.json", result)
    finally:
        allocator = torch.cuda.memory._snapshot()
        fraction = torch.cuda.get_per_process_memory_fraction()
        allowed_bytes = round(fraction * torch.cuda.mem_get_info()[1])
        write_json(output / "process.json", dict(
            pid=os.getpid(), torch=str(torch.__version__), cuda=torch.version.cuda,
            deterministic=torch.are_deterministic_algorithms_enabled(),
            cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            device=torch.cuda.get_device_name(), elapsed=time.perf_counter() - started,
            cpu_segment_trace=trace_cost,
            allocator_backend=torch.cuda.get_allocator_backend(), allowed_bytes=allowed_bytes,
            expandable_segments=any(s["is_expandable"] for s in allocator["segments"]),
            alloc_retries=torch.cuda.memory_stats()["num_alloc_retries"],
            allocated=max(peak["allocated"], torch.cuda.max_memory_allocated()),
            reserved=max(peak["reserved"], torch.cuda.max_memory_reserved()),
        ))


if __name__ == "__main__":
    main()
