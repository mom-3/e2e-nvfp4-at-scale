"""Measure cached math-SDPA batch tiling and check byte parity before selecting it.

CUDA uses the actual clean pilot model and first 33 B3 prompts. The CPU path
uses a small W4A4 Qwen with the real number of attention heads and head size.
Only a successful CUDA receipt can recommend changing tiling on an A100.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from llm_tokens.chess.attention_ablation import AttentionOptions, _chunk_rows, _dispatch, install_attention
from llm_tokens.chess.projection_precision import prepare_training_model
from llm_tokens.chess.rope import assert_rotary_config

CASES = {"math": AttentionOptions("math"), "math64": AttentionOptions("math", "fp64"),
         "fixed2048": AttentionOptions("math", key_extent=2048)}
CANDIDATES = ("pilot", "bounded")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.no_grad()
def kernel_case(options, batch, k_len, *, device, repetitions):
    heads, kv_heads, dim = 8, 4, 128
    g = torch.Generator(device=device).manual_seed(1193 + batch + k_len)
    kw = dict(device=device, generator=g, dtype=torch.bfloat16)
    q = torch.randn(batch, heads, 1, dim, **kw)
    k = torch.randn(batch, kv_heads, k_len, dim, **kw)
    v = torch.randn(batch, kv_heads, k_len, dim, **kw)
    valid = torch.arange(k_len, device=device)[None, :] >= torch.arange(batch, device=device)[:, None] % min(k_len, 17)
    mask = torch.zeros((batch, 1, 1, k_len), device=device, dtype=torch.bfloat16)
    mask.masked_fill_(~valid[:, None, None], torch.finfo(mask.dtype).min)
    modules = {
        name: SimpleNamespace(num_key_value_groups=heads // kv_heads,
                              _chess_attention_options=replace(options, decode_tiling=name)) for name in CANDIDATES
    }

    def compute(name):
        return _dispatch(modules[name], q, k, v, mask, scaling=dim ** -.5)[0]

    baseline = compute("pilot")
    optimized = compute("bounded")
    identical = torch.equal(baseline, optimized)
    difference = (baseline.float() - optimized.float()).abs().max().item()
    del baseline, optimized
    timings = {method: [] for method in CANDIDATES}
    allocated = {method: 0 for method in CANDIDATES}
    for i in range(repetitions):
        for method in (CANDIDATES if i % 2 == 0 else reversed(CANDIDATES)):
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                original = torch.cuda.memory_allocated(device)
            start = time.perf_counter()
            result = compute(method)
            sync(device)
            timings[method].append(1000 * (time.perf_counter() - start))
            if device.type == "cuda":
                allocated[method] = max(allocated[method], torch.cuda.max_memory_allocated(device) - original)
            del result
    chunks = {}
    for name, m in modules.items():
        rows = _chunk_rows(m._chess_attention_options, heads, 1, k_len, dim, grad_enabled=False, element_bytes=2)
        chunks[name] = math.ceil(batch / rows)
    return dict(batch=batch, keys=k_len, chunks=chunks, equal=identical, max_abs=difference,
                latency_ms={name: median(x) for name, x in timings.items()}, workspace_bytes=allocated)


def model_inputs(model_dir, benchmark_dir, device):
    if model_dir is None:
        if device.type == "cuda":
            raise ValueError("The A100 gate needs the clean pilot model")
        cfg = Qwen3Config(vocab_size=85, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                          num_attention_heads=8, num_key_value_heads=4, head_dim=128, rope_theta=1000000,
                          max_position_embeddings=3072, attention_dropout=0., bos_token_id=0, pad_token_id=0,
                          eos_token_id=1, use_sliding_window=False)
        cfg._attn_implementation = "sdpa"
        model = Qwen3ForCausalLM(cfg)
        rows = [[(i * 3 + j * 11) % 82 + 2 for j in range(8 + i % 5)] for i in range(33)]
    else:
        import pyarrow.parquet as pq

        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, attn_implementation="sdpa")
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
        if benchmark_dir is None:
            benchmark_dir = model_dir.parent.parent / "data" / "data" / "benchmark"
        prompts = next(pq.ParquetFile(benchmark_dir / "test_B3.parquet").iter_batches(batch_size=33, columns=["prompt"]))
        rows = [tokenizer.encode(text, add_special_tokens=False) for text in prompts.column(0).to_pylist()]
    assert len(rows) == 33 and min(map(len, rows)) > 0 and max(map(len, rows)) < 2040
    assert_rotary_config(model, 1000000)
    prepare_training_model(model, "nvfp4", "adamw", backward_mode="bf16")
    model.to(device).eval()
    width = max(map(len, rows))
    ids = torch.tensor([[0] * (width-len(row)) + row for row in rows], device=device)
    mask = torch.tensor([[0] * (width-len(row)) + [1] * len(row) for row in rows], device=device)
    return model, ids, mask


@torch.no_grad()
def trajectories(model, ids, mask, options):
    install_attention(model, options)
    device = ids.device
    # First four columns after prefill are teacher-forced across both candidates.
    # Then run eight draws from the actual cached distributions and compare the
    # entire log distributions conditional on the sampled history, not just argmax.
    g = torch.Generator(device=device).manual_seed(42)
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    out = model(ids, attention_mask=mask, position_ids=pos, use_cache=True)
    log_scores, draws = [], []
    for col in range(12):
        logits = out.logits[:, -1].float()
        log_scores.append(logits.log_softmax(-1))
        if col < 4:
            token = ((torch.arange(ids.shape[0], device=device) + col * 7) % 82 + 2)[:, None]
        else:
            token = torch.multinomial(logits.softmax(-1), 1, generator=g)
            draws.append(token)
        if col < 11:
            mask = torch.cat([mask, torch.ones_like(token)], dim=1)
            out = model(token, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True)-1,
                        past_key_values=out.past_key_values, use_cache=True)
    scores = torch.stack(log_scores, dim=1)
    tokens = torch.cat(draws, dim=1)
    return {k: digest(v) for k, v in dict(teacher=scores[:, :4], scores=scores, tokens=tokens,
                                           chosen=scores[:, 4:].gather(-1, tokens[..., None]), rng=g.get_state()).items()}


def evaluate(device, model_dir, benchmark_dir):
    torch.manual_seed(129)
    if device.type == "cuda" and ("A100" not in torch.cuda.get_device_name(device) or torch.cuda.device_count() != 1):
        raise ValueError("Expected one A100 for production decode parity")
    rows = ([(17, 65), (32, 127), (33, 257), (128, 513), (128, 1025), (256, 2017)]
            if device.type == "cuda" else [(17, 65), (33, 257)])
    repetitions = 6 if device.type == "cuda" else 2
    timings, cell_speed = {}, {}
    for label, options in CASES.items():
        timings[label] = [kernel_case(options, b, k, device=device, repetitions=repetitions) for b, k in rows]
        ratios = [r["latency_ms"]["pilot"] / r["latency_ms"]["bounded"] for r in timings[label]]
        cell_speed[label] = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model, ids, mask = model_inputs(model_dir, benchmark_dir, device)
    comparisons = {}
    if device.type == "cuda":
        # Warm the model's projection kernels and KV path before timing either tiling.
        trajectories(model, ids, mask, CASES["math"])
    for label, options in CASES.items():
        attempts = {}
        times = {key: [] for key in CANDIDATES}
        peaks = {key: 0 for key in CANDIDATES}
        repeatable = True
        order = (*CANDIDATES, *reversed(CANDIDATES)) if device.type == "cuda" else CANDIDATES
        for key in order:
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            hashes = trajectories(model, ids, mask, replace(options, decode_tiling=key))
            sync(device)
            times[key].append((time.perf_counter() - start) * 1000)
            if device.type == "cuda":
                peaks[key] = max(peaks[key], torch.cuda.max_memory_allocated(device))
            if key in attempts and attempts[key] != hashes:
                repeatable = False
            attempts[key] = hashes
        comparisons[label] = dict(equal=repeatable and attempts["pilot"] == attempts["bounded"],
                                  hashes=attempts, latency_ms={k: median(v) for k, v in times.items()},
                                  peak_allocated_bytes=peaks)
    exact = all(r["equal"] for records in timings.values() for r in records) and all(x["equal"] for x in comparisons.values())
    peak = max(r["workspace_bytes"]["bounded"] for records in timings.values() for r in records)
    macro_speed = math.exp(sum(map(math.log, cell_speed.values())) / len(cell_speed))
    # Select the new scheduling rule only if it clears the paired benchmark with
    # headroom, without a material slowdown for any attention treatment.
    model_speed = math.exp(sum(math.log(r["latency_ms"]["pilot"] / r["latency_ms"]["bounded"])
                               for r in comparisons.values()) / len(comparisons))
    fast_ok = (device.type == "cuda" and exact and peak <= 3 * 1024**3 and macro_speed >= 1.02
               and min(cell_speed.values()) >= 0.95 and model_speed >= 0.95)
    return dict(device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                torch=torch.__version__, cuda=torch.version.cuda, exact=exact, fast_ok=fast_ok,
                max_extra_allocated_bytes=peak, geometric_speedup=macro_speed, full_model_geometric_speedup=model_speed, per_treatment_speedup=cell_speed,
                timing_method=f"paired alternating synchronized wall-clock median of {repetitions} per method/shape",
                kernels=timings, full_model=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--benchmark-dir", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    try:
        report = evaluate(torch.device(args.device), args.model_dir, args.benchmark_dir)
    except Exception as error:
        if args.device == "cpu":
            raise
        # A failed optional optimization leaves the published pilot path available.
        report = dict(fast_ok=False, exact=False, error=f"{type(error).__name__}: {error}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(args.output)
    if args.device == "cpu" and not report["exact"]:
        raise AssertionError("CPU decode tiling changed attention or model outputs")
    print("DECODE_TILING_GATE", {k: report.get(k) for k in ("exact", "fast_ok", "geometric_speedup", "error")}, flush=True)


if __name__ == "__main__":
    main()
