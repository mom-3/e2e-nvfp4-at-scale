"""Observe HF turns in a local replay. Wrap a Python entry script, e.g. phase.py train.

Writes CPU stop lengths and a bounded CPU/CUDA trace from prepare-inputs through
sampling and the stop poll of a selected tick. Never use trace timings for A/B.
"""
import argparse
from contextlib import ExitStack
import functools
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time
from unittest.mock import patch

import torch
from verl.workers.rollout.hf_rollout import CUDATurnRollout


def bits(tensor):
    raw = tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8)
    return [str(tensor.dtype), list(tensor.shape), hashlib.sha256(raw.numpy().tobytes()).hexdigest()]


def install(stack, folder, segment, ticks, expanded=False, hashes=False):
    original = CUDATurnRollout._generate_hf
    index = 0

    @functools.wraps(original)
    def generate(engine, **kwargs):
        nonlocal index
        index += 1
        batch, width = kwargs["input_ids"].shape
        tick = 0
        prof = None

        def close_trace():
            nonlocal prof
            if prof is not None:
                prof.stop()
                prof.export_chrome_trace(str(folder / f"segment-{index}-tick-{tick}.json"))
                prof = None

        prepare = engine.module.prepare_inputs_for_generation
        @functools.wraps(prepare)
        def prepare_tick(*args, **kw):
            nonlocal tick, prof
            close_trace()
            tick += 1
            if tick in ticks:
                activities = [torch.profiler.ProfilerActivity.CPU]
                if kwargs["input_ids"].is_cuda:
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                prof = torch.profiler.profile(activities=activities, record_shapes=True)
                prof.start()
            return prepare(*args, **kw)

        with ExitStack() as local:
            if expanded:
                from expanded_replay import ExpandedCache, expanded_attention
                from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS
                from transformers.integrations.sdpa_attention import sdpa_attention_forward

                import transformers

                assert transformers.__version__ == "4.51.3"
                model = engine.module
                assert model.config.model_type == "qwen3" and model.config._attn_implementation == "sdpa"
                assert (model.config.num_attention_heads, model.config.num_key_value_heads, model.config.head_dim) == (8, 4, 128)
                assert ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa_attention_forward
                assert not any(hasattr(layer.self_attn, "_chess_attention_options") for layer in model.model.layers)
                original_generate = model.generate

                def with_cache(**inputs):
                    cache = ExpandedCache(width + inputs["max_new_tokens"] - 1)
                    previous = inputs.get("past_key_values")
                    if previous is not None:
                        assert previous.get_seq_length() == 0
                        if hasattr(previous, "_chess_left_padding"):
                            cache._chess_left_padding = previous._chess_left_padding
                    inputs["past_key_values"] = cache
                    return original_generate(**inputs)

                local.enter_context(patch.dict(ALL_ATTENTION_FUNCTIONS, {"sdpa": expanded_attention}))
                local.enter_context(patch.object(model, "generate", with_cache))
            if index == segment:
                local.enter_context(patch.object(engine.module, "prepare_inputs_for_generation", prepare_tick))
            began = time.perf_counter()
            try:
                result = original(engine, **kwargs)
            finally:
                close_trace()
        elapsed = time.perf_counter() - began
        lengths = result.batch["response_lengths"]
        assert lengths.device.type == "cpu"
        with (folder / "turns.jsonl").open("a") as out:
            print(json.dumps(dict(segment=index, B=batch, W=width, draws=result.batch["responses"].size(1),
                                  lengths=lengths.tolist(), seconds=elapsed, profiled=index == segment,
                                  scores="rollout_log_probs" in result.batch)), file=out)
        if hashes:
            with (folder / "hashes.jsonl").open("a") as out:
                print(json.dumps(dict(segment=index, fields={k: bits(v) for k, v in sorted(result.batch.items())},
                                      rng=bits(engine.generator.get_state())), sort_keys=True), file=out)
        return result

    stack.enter_context(patch.object(CUDATurnRollout, "_generate_hf", generate))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--segment", default=1, type=int)
    parser.add_argument("--ticks", default="1,2,128,512,900")
    parser.add_argument("--expanded", action="store_true", help="Use the isolated expanded cache on native HF turns")
    parser.add_argument("--hashes", action="store_true", help="Hash segment fields and RNG for parity, outside timing")
    parser.add_argument("script", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        install(stack, options.out, options.segment, set(map(int, options.ticks.split(","))),
                options.expanded, options.hashes)
        sys.argv = [str(options.script), *options.args]
        sys.path.insert(0, str(options.script.resolve().parent))
        runpy.run_path(str(options.script), run_name="__main__")
