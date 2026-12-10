# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Rollout with huggingface models.
TODO: refactor this class. Currently, it will hang when using FSDP HybridShard. We should actually create a single
GPU model. Then, get full state_dict and bind the state_dict to the single GPU model. Then, use the single GPU model
to perform generation.
"""

import contextlib
import os

import torch
import torch.distributed
from tensordict import TensorDict
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import GenerationConfig, __version__ as transformers_version
from transformers.cache_utils import Cache, DynamicCache, StaticCache

from verl import DataProto
from verl.utils.device import get_device_name, get_torch_device
from verl.utils.torch_functional import get_response_mask

from .base import BaseRollout

__all__ = ["HFRollout"]


class HFRollout(BaseRollout):
    def __init__(self, module: nn.Module, config):
        super().__init__()
        self.config = config
        self.module = module

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        batch_size = prompts.batch.batch_size[0]
        num_chunks = max(batch_size // self.config.get("micro_batch_size", batch_size), 1)
        batch_prompts = prompts.chunk(chunks=num_chunks)
        output = [self._generate_minibatch(p) for p in batch_prompts]
        output = DataProto.concat(output)
        return output

    @torch.no_grad()
    def _generate_minibatch(self, prompts: DataProto) -> DataProto:
        # make sampling args can be overridden by inputs
        do_sample = prompts.meta_info.get("do_sample", self.config.do_sample)
        is_validate = prompts.meta_info.get("validate", False)

        temperature = prompts.meta_info.get("temperature", self.config.temperature)
        response_length = prompts.meta_info.get("response_length", self.config.response_length)
        top_p = prompts.meta_info.get("top_p", self.config.get("top_p", 1.0))
        top_k = max(0, prompts.meta_info.get("top_k", self.config.get("top_k", 0)))  # to be compatible with vllm

        if not do_sample:
            # do_sample==False -> greedy decoding
            kwargs = {
                "do_sample": False,
                "num_beams": 1,
            }
        elif is_validate:
            # do validate and do sample -> use val_kwargs
            kwargs = {
                "do_sample": True,
                "num_beams": 1,
                "top_k": max(0, self.config.val_kwargs.top_k),  # to be compatible with vllm
                "top_p": self.config.val_kwargs.top_p,
                "temperature": self.config.val_kwargs.temperature,
                "num_return_sequences": 1,  # if validate, already repeat in ray_trainer
            }
        else:
            # do_sample -> use rollout config
            kwargs = {
                "do_sample": True,
                "num_beams": 1,
                "top_p": top_p,
                "top_k": top_k,
                "temperature": temperature,
                "num_return_sequences": self.config.n,
            }

        # make config according to generate mode
        generation_config = GenerationConfig(**kwargs)

        idx = prompts.batch["input_ids"]  # (bs, prompt_length)
        prompt_length = idx.size(1)
        attention_mask = prompts.batch["attention_mask"]  # left-padded attention_mask
        position_ids = prompts.batch["position_ids"]

        # used to construct attention_mask
        eos_token_id = prompts.meta_info["eos_token_id"]
        pad_token_id = prompts.meta_info["pad_token_id"]

        self.module.eval()
        param_ctx = contextlib.nullcontext()

        if isinstance(self.module, FSDP):
            # recurse need to set to False according to https://github.com/pytorch/pytorch/issues/100069
            param_ctx = FSDP.summon_full_params(self.module, writeback=False, recurse=False)
        with param_ctx, torch.autocast(device_type=get_device_name(), dtype=torch.bfloat16):
            output = self.module.generate(
                input_ids=idx,
                attention_mask=attention_mask,
                position_ids=position_ids,
                do_sample=do_sample,
                max_new_tokens=response_length,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                generation_config=generation_config,
                output_scores=False,  # this is potentially very large
                return_dict_in_generate=True,
                use_cache=True,
            )

        # TODO: filter out the seq with no answers like ds-chat
        seq = output.sequences
        generated_batch_size = seq.size(0)  # bs * num_return_sequences

        # huggingface generate will stop generating when all the batch reaches [EOS].
        # We have to pad to response_length
        sequence_length = prompt_length + self.config.response_length
        delta_length = sequence_length - seq.shape[1]

        if delta_length > 0:
            delta_tokens = torch.ones(size=(generated_batch_size, delta_length), device=seq.device, dtype=seq.dtype)
            delta_tokens = pad_token_id * delta_tokens
            seq = torch.cat((seq, delta_tokens), dim=1)
        assert seq.shape[1] == sequence_length

        # make necessary reputations if num_return_sequences > 1
        num_return_sequences = kwargs.get("num_return_sequences", 1)
        if num_return_sequences > 1:
            position_ids = position_ids.repeat_interleave(num_return_sequences, dim=0)
            attention_mask = attention_mask.repeat_interleave(num_return_sequences, dim=0)

        prompt = seq[:, :prompt_length]  # (generated_batch_size, prompt_length)
        response = seq[:, prompt_length:]  # (generated_batch_size, response_length)

        response_length = response.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).repeat(generated_batch_size, 1)

        response_position_ids = position_ids[:, -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

        response_attention_mask = get_response_mask(
            response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype
        )
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)

        batch = TensorDict(
            {
                "prompts": prompt,
                "responses": response,
                "input_ids": seq,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            batch_size=generated_batch_size,
        )

        # empty cache before compute old_log_prob
        get_torch_device().empty_cache()

        self.module.train()
        return DataProto(batch=batch)



class XLATurnRollout(HFRollout):
    """Token sampler for the existing chess multi-turn controller on a sharded HF model."""

    def __init__(self, module, config, mesh):
        super().__init__(module, config)
        self.mesh = mesh
        self.device = next(module.parameters()).device
        self.generator = torch.Generator(device="cpu").manual_seed(int(config.get("seed", 42)))

    @torch.no_grad()
    def generate_sequences(self, prompts, *, stop_token_ids, max_tokens, n):
        from llm_tokens.chess.xla_ops import causal_mask
        from torch_xla.distributed.spmd import mark_sharding

        if n != 1:
            raise ValueError("The chess controller must expand sampling groups")
        count = len(prompts)
        width = int(self.config.max_model_len)
        batch_size = max(count, int(self.config.get("xla_decode_batch", count)))
        batch_size = ((batch_size + self.mesh.size() - 1) // self.mesh.size()) * self.mesh.size()
        pad_id, eos_id = (prompts.meta_info[key] for key in ("pad_token_id", "eos_token_id"))
        stop_ids = set(stop_token_ids) | {eos_id}
        current = [list(row) for row in prompts.non_tensor_batch["raw_prompt_ids"]]
        contexts = torch.full((batch_size, width), pad_id, dtype=torch.long)
        lengths = torch.zeros(batch_size, dtype=torch.long)
        response_lengths = torch.zeros(count, dtype=torch.long)
        for idx, tokens in enumerate(current):
            if not 0 < len(tokens) < width:
                raise ValueError("Rollout context is outside the static XLA bucket")
            lengths[idx] = len(tokens)
            contexts[idx, :len(tokens)] = torch.tensor(tokens)
        position = torch.arange(width)
        response = torch.full((count, max_tokens), pad_id, dtype=torch.long)
        log_prob = torch.zeros((count, max_tokens), dtype=torch.float32)
        live = torch.arange(batch_size) < count
        sampling = self.config.val_kwargs if prompts.meta_info.get("validate", False) else self.config
        do_sample = prompts.meta_info.get("do_sample", True)
        temperature = float(sampling.temperature) if do_sample else 1.0
        if do_sample and (temperature <= 0 or sampling.get("top_p", 1.0) != 1.0 or sampling.get("top_k", -1) > 0):
            raise ValueError("XLA chess rollout requires positive temperature and untruncated sampling")
        self.module.eval()

        for step in range(max_tokens):
            if not live.any():
                break
            ids = contexts.to(self.device)
            mask = (position < lengths[:, None].clamp_min(1)).to(self.device)
            positions = (lengths - 1).clamp_min(0).to(self.device)
            mark_sharding(ids, self.mesh, ("data", None))
            mark_sharding(mask, self.mesh, ("data", None))
            mark_sharding(positions, self.mesh, ("data",))
            logits = self.module(input_ids=ids, attention_mask=causal_mask(mask), use_cache=False).logits
            logits = logits.gather(1, positions[:, None, None].expand(-1, 1, logits.size(-1))).squeeze(1)
            distribution = (logits.float().cpu() / temperature).log_softmax(-1)
            if do_sample:
                token = torch.multinomial(distribution.exp(), 1, generator=self.generator).squeeze(1)
            else:
                token = distribution.argmax(-1)
            response[live[:count], step] = token[:count][live[:count]]
            chosen = distribution.gather(1, token[:, None]).squeeze(1)
            log_prob[live[:count], step] = chosen[:count][live[:count]]
            rows = live.nonzero(as_tuple=True)[0]
            contexts[rows, lengths[rows]] = token[rows]
            response_lengths += live[:count]
            lengths += live
            live &= (lengths < width) & ~torch.isin(token, torch.tensor(sorted(stop_ids)))

        return DataProto(batch=TensorDict(
            {"responses": response, "rollout_log_probs": log_prob, "response_lengths": response_lengths},
            batch_size=count,
        ))


class _PrefixCache(Cache):
    """Dynamic attention geometry with one statically allocated BF16 storage slab."""

    def __init__(self, storage):
        super().__init__()
        self.storage = storage
        self.length = 0

    def get_seq_length(self, layer_idx=0):
        return self.length

    def get_max_cache_shape(self):
        return self.storage.max_cache_len

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # This segment decoder only appends a contiguous prompt and single tokens.
        # Copy into the real lanes. The unused tail of the slab is never read.
        rows, width = key_states.size(0), key_states.size(-2)
        if layer_idx == 0:
            self.length += width
        keys = self.storage.key_cache[layer_idx][:rows, :, :self.length]
        values = self.storage.value_cache[layer_idx][:rows, :, :self.length]
        keys[:, :, -width:].copy_(key_states)
        values[:, :, -width:].copy_(value_states)
        return keys, values


class _TurnDynamicCache(DynamicCache):
    """Owned KV for one HF sample/greedy call. Attention sees only the written prefix."""

    _GROWTH = 128

    def __init__(self, limit, *, fused_copy=False):
        super().__init__()
        self.limit = limit
        self._slabs = []
        self._bases = []
        self._append_one = None
        if fused_copy:
            from llm_tokens.chess.rollout_kv import append_one_if_supported
            self._append_one = append_one_if_supported

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        start = self.get_seq_length(layer_idx)
        num_columns = key_states.size(-2)
        end = start + num_columns
        if end > self.limit:
            raise ValueError(f"Chess turn KV length {end} exceeds the segment limit {self.limit}")
        first = layer_idx == len(self._slabs)
        if first or end > self._slabs[layer_idx].size(-2):
            previous_capacity = end if first else self._slabs[layer_idx].size(-2)
            capacity = min(self.limit, max(end, previous_capacity + self._GROWTH))
            batch, heads, _, width = key_states.shape
            slab = key_states.new_empty((2, batch, heads, capacity, width))
            if first:
                self._slabs.append(slab)
                self._bases.append(slab.unbind(0))
            else:
                slab[..., :start, :].copy_(self._slabs[layer_idx][..., :start, :])
                self._slabs[layer_idx] = slab
                self._bases[layer_idx] = slab.unbind(0)
        else:
            slab = self._slabs[layer_idx]

        key_base, value_base = self._bases[layer_idx]
        if not (num_columns == 1 and self._append_one is not None
                and self._append_one(key_states, value_states, slab, start)):
            key_base.narrow(2, start, num_columns).copy_(key_states)
            value_base.narrow(2, start, num_columns).copy_(value_states)
        keys = key_base.narrow(2, 0, end)
        values = value_base.narrow(2, 0, end)
        if layer_idx == 0:
            self._seen_tokens = end
        if first:
            self.key_cache.append(keys)
            self.value_cache.append(values)
            # Preserve prefill SDPA layout. Only our slab outlives this call's packed QKV.
            return key_states, value_states
        self.key_cache[layer_idx] = keys
        self.value_cache[layer_idx] = values
        return keys, values


class CUDATurnRollout(HFRollout):
    """Generate chess segments with the CUDA KV cache and behavior-token log probabilities."""

    # The chess turn controller can omit log-probability stitching for this sampler's validation calls.
    skip_validation_scores = True

    def __init__(self, module, config, *, collect_log_probs=True):
        super().__init__(module, config)
        self.device = next(module.parameters()).device
        self.collect_log_probs = collect_log_probs
        # The eager sampler exercises hundreds of distinct allocation sizes per turn.
        # Bound the native allocator's retained blocks across rollout, update and eval.
        budget_mib = os.environ.get("CHESS_BITEXACT_ALLOCATOR_MIB")
        if budget_mib is not None and self.device.type == "cuda":
            total_bytes = torch.cuda.mem_get_info(self.device)[1]
            fraction = int(budget_mib) * 2**20 / total_bytes
            if not 0 < fraction <= 1 or torch.cuda.get_allocator_backend() != "native":
                raise ValueError("CHESS_BITEXACT_ALLOCATOR_MIB requires a positive in-device budget and native CUDA allocator")
            current = torch.cuda.get_per_process_memory_fraction(self.device)
            torch.cuda.set_per_process_memory_fraction(min(current, fraction), self.device)
        # The pinned native Qwen3 SDPA expands grouped K/V to new contiguous
        # tensors. Other attention treatments can consume the raw cache strides.
        request_kv = os.environ.get("CHESS_BITEXACT_KV") == "1"
        request_mask = os.environ.get("CHESS_BITEXACT_MASK") == "1" and self.device.type == "cuda"
        native_dynamic = (
            (request_kv or request_mask)
            and transformers_version == "4.51.3"
            and getattr(module, "_projection_precision_mode", None) == "nvfp4"
            and module.config.model_type == "qwen3"
            and module.config._attn_implementation == "sdpa"
            and module.config.num_attention_heads > module.config.num_key_value_heads > 1
            and module.config.sliding_window is None
            and module.generation_config.num_beams == 1
            and module.generation_config.num_return_sequences == 1
            and module.generation_config.penalty_alpha is None
            and not any(hasattr(layer.self_attn, "_chess_attention_options") for layer in module.model.layers)
        )
        self._turn_kv = request_kv and native_dynamic
        self._fused_kv_copy = (self._turn_kv and self.device.type == "cuda"
                               and os.environ.get("CHESS_BITEXACT_KV_COPY") == "1")
        self._turn_mask = False
        if request_mask and native_dynamic:
            from llm_tokens.chess.rollout_mask import install_rollout_mask
            self._turn_mask = install_rollout_mask(module.model)
        self._score_free_return = os.environ.get("CHESS_BITEXACT_EVAL_RETURN") == "1"
        seed = int(config.get("seed", 42))
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.compile_decode = bool(config.get("compile_decode", False))
        self.use_static_cache = self.compile_decode or bool(config.get("use_static_cache", False))
        # Eager attention can consume just the written prefix. Fixed-width compiled
        # attention keeps the same input shapes as cache_position advances.
        self._prefix_attention = self.use_static_cache and not self.compile_decode
        self.compact_interval = int(config.get("compact_interval", 0))
        self.compact_min_bucket = int(config.get("compact_min_bucket", 0))
        self.decode_micro_batch_size = int(config.get("decode_micro_batch_size", 0))
        self._static_cache = None
        self._compiled_decode = None
        if self.compile_decode:
            # CPU replay checks Dynamo capture with the original ATen kernels.
            # Production uses Inductor with graph pools off and explicit BF16 round trips.
            kwargs = ({"options": {"triton.cudagraphs": False, "emulate_precision_casts": True}}
                      if self.device.type == "cuda" else {"backend": "eager"})
            self._compiled_decode = torch.compile(self.module.forward, fullgraph=True, **kwargs)

    _STATIC_ROWS = 32

    @property
    def supports_row_token_limits(self):
        return self.use_static_cache or self.compact_interval > 0

    @torch.no_grad()
    def generate_sequences(self, prompts, *, stop_token_ids, max_tokens, n):
        if n != 1:
            raise ValueError("The chess controller must expand sampling groups")
        pad_id = prompts.meta_info["pad_token_id"]
        stops = list(dict.fromkeys([prompts.meta_info["eos_token_id"], *stop_token_ids]))
        sampling = self.config.val_kwargs if prompts.meta_info.get("validate", False) else self.config
        do_sample = prompts.meta_info.get("do_sample", True)
        temperature = float(sampling.temperature) if do_sample else 1.0
        if do_sample and temperature <= 0:
            raise ValueError("Sampling requires a positive temperature")
        max_tokens = min(max_tokens, int(self.config.max_model_len) - prompts.batch["input_ids"].size(1))
        if max_tokens < 1:
            raise ValueError("No generation budget remains in the configured model context")

        self.module.eval()
        if self.compile_decode:
            from llm_tokens.chess.projection_precision import refresh_quantized_weights
            refresh_quantized_weights(self.module)
        cap = self.decode_micro_batch_size if self.decode_micro_batch_size > 0 else len(prompts)
        if self.use_static_cache:
            cap = min(cap, self._STATIC_ROWS)
        manual = self.use_static_cache or (self.compact_interval > 0 and max_tokens > self.compact_interval)
        generate = self._generate_compacted if manual else self._generate_hf
        # Validation consumes tokens and rewards only. Avoid retaining HF's vocabulary score
        # tensor for every decode step, without changing sampling or the generator stream.
        need_scores = self.collect_log_probs and not prompts.meta_info.get("validate", False)
        collect_full = need_scores and prompts.meta_info.get(
            "collect_full_log_probs",
            self.config.get("collect_full_log_probs", False),
        )
        if collect_full and not do_sample:
            raise ValueError("Exact behavior distributions require stochastic sampling")
        chunks = []
        for start in range(0, len(prompts), cap):
            rows = slice(start, start + cap)
            limits = {}
            if self._turn_mask and not manual:
                from llm_tokens.chess.rollout_mask import canonical_padding
                limits["left_padding"] = canonical_padding(prompts.batch["attention_mask"][rows], self.device)
            if collect_full:
                limits["collect_full_log_probs"] = True
            if manual and "response_token_limit" in prompts.batch:
                limits["row_limits"] = prompts.batch["response_token_limit"][rows].to(self.device)
            chunks.append(generate(
                input_ids=prompts.batch["input_ids"][rows].to(self.device),
                attention_mask=prompts.batch["attention_mask"][rows].to(self.device),
                pad_id=pad_id, stops=stops, do_sample=do_sample,
                temperature=temperature, max_tokens=max_tokens, need_scores=need_scores, **limits,
            ))
        if len(chunks) == 1:
            return chunks[0]
        width = max(chunk.batch["responses"].size(1) for chunk in chunks)
        for chunk in chunks:
            delta = width - chunk.batch["responses"].size(1)
            if delta:
                for key, fill in (("responses", pad_id), ("rollout_log_probs", 0.0)):
                    if key in chunk.batch:
                        chunk.batch[key] = torch.nn.functional.pad(chunk.batch[key], (0, delta), value=fill)
                if "rollout_vocab_log_probs" in chunk.batch:
                    chunk.batch["rollout_vocab_log_probs"] = torch.nn.functional.pad(
                        chunk.batch["rollout_vocab_log_probs"], (0, 0, 0, delta), value=-torch.inf
                    )
        return DataProto.concat(chunks)

    def _generate_hf(self, *, input_ids, attention_mask, pad_id, stops, do_sample, temperature, max_tokens, need_scores,
                     collect_full_log_probs=False, left_padding=None):
        kwargs = dict(temperature=temperature, top_k=0, top_p=1.0) if do_sample else {}
        gen_cfg_kwargs = dict(do_sample=do_sample, pad_token_id=pad_id, eos_token_id=stops, **kwargs)
        structured = need_scores or not self._score_free_return
        cache_args = {}
        if self._turn_kv:
            # The last sampled token is never fed back. Each environment turn gets fresh storage.
            cache_args["past_key_values"] = _TurnDynamicCache(input_ids.size(1) + max_tokens - 1,
                                                              fused_copy=self._fused_kv_copy)
        if left_padding is not None:
            if not cache_args:
                cache_args["past_key_values"] = DynamicCache()
            cache_args["past_key_values"]._chess_left_padding = left_padding
        devices = [self.device.index] if self.device.type == "cuda" else []
        device_rng = torch.cuda if devices else torch
        with torch.random.fork_rng(devices=devices):
            device_rng.set_rng_state(self.generator.get_state(), *devices)
            output = self.module.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                generation_config=GenerationConfig(**gen_cfg_kwargs),
                max_new_tokens=max_tokens, output_scores=need_scores, return_dict_in_generate=structured,
                use_cache=True, **cache_args,
            )
            del cache_args  # Score-free evaluation can release all per-turn slabs here.
            self.generator.set_state(device_rng.get_rng_state(*devices))

        sequences = output.sequences if structured else output
        responses = sequences[:, input_ids.size(1):]
        stop_mask = torch.isin(responses, torch.tensor(stops, device=self.device))
        positions = torch.arange(responses.size(1), device=self.device)
        lengths = torch.where(stop_mask, positions + 1, responses.size(1)).amin(dim=1)
        result = {"responses": responses.cpu(), "response_lengths": lengths.cpu()}
        if need_scores:
            # HF already holds the score history. Bound the extra vocabulary-sized temporaries.
            log_probs = torch.empty_like(responses, dtype=torch.float32)
            if collect_full_log_probs:
                vocab_size = self.module.config.vocab_size
                full = torch.empty((*responses.shape, vocab_size), device="cpu", dtype=torch.float32)
            for start in range(0, responses.size(1), 64):
                cols = slice(start, start + 64)
                scores = torch.stack(output.scores[cols], dim=1).float()
                distribution = scores.log_softmax(-1)
                log_probs[:, cols] = distribution.gather(-1, responses[:, cols, None]).squeeze(-1)
                if collect_full_log_probs:
                    full[:, cols].copy_(distribution)
            result["rollout_log_probs"] = log_probs.cpu()
            if collect_full_log_probs:
                result["rollout_vocab_log_probs"] = full
        return DataProto(batch=TensorDict(result, batch_size=input_ids.size(0)))

    @staticmethod
    def _next_bucket(n_active: int, max_bucket: int, min_bucket: int) -> int:
        bucket = max(1, min_bucket)
        while bucket < n_active and bucket < max_bucket:
            bucket *= 2
        return min(bucket, max_bucket)

    def _workspace(self):
        if self._static_cache is None:
            self._static_cache = StaticCache(
                config=self.module.config, max_batch_size=self._STATIC_ROWS,
                max_cache_len=int(self.config.max_model_len), device=self.device, dtype=torch.bfloat16,
            )
        elif not self._prefix_attention:
            self._static_cache.reset()
        if self._prefix_attention:
            # Every visible column is overwritten in the real lanes before attention reads it.
            return _PrefixCache(self._static_cache)
        return self._static_cache

    @torch.no_grad()
    def _generate_compacted(self, *, input_ids, attention_mask, pad_id, stops, do_sample, temperature,
                            max_tokens, need_scores, row_limits=None, collect_full_log_probs=False):
        """One fixed workspace for static decode. Dynamic decode may pack survivors."""
        bs, prompt_len = input_ids.shape
        device = self.device
        capacity = self._STATIC_ROWS if self.compile_decode else bs
        lane = torch.arange(capacity, device=device)
        active_idx = torch.where(lane < bs, lane, -1)
        finished = active_idx < 0
        # An inactive lane may still write its old value. Give every dummy its own sink.
        write_idx = torch.where(finished, bs + lane, active_idx)
        storage_rows = bs + capacity
        responses = input_ids.new_full((storage_rows, max_tokens), pad_id)
        lengths = input_ids.new_full((storage_rows,), max_tokens)
        if row_limits is not None:
            lengths[:bs] = row_limits.clamp(0, max_tokens)
            lane_limits = lengths[write_idx]
            finished |= lane_limits <= 0
        log_probs = torch.zeros((storage_rows, max_tokens), dtype=torch.float32, device=device) if need_scores else None
        if collect_full_log_probs:
            full = torch.full((storage_rows, max_tokens, self.module.config.vocab_size), -torch.inf,
                              dtype=torch.float32, device=device)
        stop_tensor = input_ids.new_tensor(stops)

        if capacity > bs:
            input_ids = torch.nn.functional.pad(input_ids, (0, 0, 0, capacity - bs), value=pad_id)
            attention_mask = torch.nn.functional.pad(attention_mask, (0, 0, 0, capacity - bs))
            attention_mask[bs:, -1] = 1  # Give each dummy a valid prefill key.
        logical_pos = attention_mask.long().cumsum(-1) - 1
        logical_pos.masked_fill_(attention_mask == 0, 1)  # HF generation convention
        next_pos = logical_pos[:, -1:].contiguous() + 1

        cache = self._workspace() if self.use_static_cache else None
        prefill_slots = torch.arange(prompt_len, device=device)
        output = self.module(
            input_ids=input_ids, position_ids=logical_pos, attention_mask=attention_mask,
            past_key_values=cache, cache_position=prefill_slots, use_cache=True, logits_to_keep=1,
        )
        cache, logits = output.past_key_values, output.logits[:, -1, :]
        del output
        mask_width = int(self.config.max_model_len) if self.use_static_cache else prompt_len + max_tokens
        mask = attention_mask.new_zeros((capacity, mask_width))
        mask[:, :prompt_len] = attention_mask
        slot = input_ids.new_full((1,), prompt_len)
        valid_lanes = bs
        poll = max(1, self.compact_interval)
        decode = self._compiled_decode or self.module
        for step in range(max_tokens):
            scores = logits[:valid_lanes].float()
            if do_sample and temperature != 1.0:
                scores = scores / temperature
            if do_sample:
                tok = torch.multinomial(scores.softmax(-1), 1, generator=self.generator).squeeze(-1)
            else:
                tok = scores.argmax(-1)
            dest = write_idx[:valid_lanes]
            if log_probs is not None:
                distribution = scores.log_softmax(-1)
                chosen = distribution.gather(1, tok[:, None]).squeeze(1)
                log_probs[dest, step] = torch.where(finished[:valid_lanes], 0.0, chosen)
                if collect_full_log_probs:
                    full[dest, step] = distribution
            if valid_lanes < len(finished):
                tok = torch.nn.functional.pad(tok, (0, len(finished) - valid_lanes), value=pad_id)
            responses[write_idx, step] = torch.where(finished, pad_id, tok)
            hit = ~finished & torch.isin(tok, stop_tensor)
            lengths[write_idx] = torch.where(hit, step + 1, lengths[write_idx])
            finished |= hit
            if row_limits is not None:
                finished |= step + 1 >= lane_limits
            if step + 1 == max_tokens:
                break

            if (step + 1) % poll == 0:
                n_active = int((~finished).sum().item())
                if n_active == 0:
                    break
                if not self.use_static_cache and n_active <= len(finished) // 2:
                    floor = self.compact_min_bucket if self.compact_min_bucket > 0 else max(8, bs // 4)
                    bucket = self._next_bucket(n_active, len(finished), floor)
                    if bucket < len(finished):
                        keep = (~finished).nonzero(as_tuple=True)[0]
                        # DynamicCache expects all lanes in the new bucket.
                        gather = torch.cat((keep, keep[:1].expand(bucket - n_active)))
                        cache.batch_select_indices(gather)
                        mask, next_pos, tok = mask[gather], next_pos[gather], tok[gather]
                        if row_limits is not None:
                            lane_limits = lane_limits[gather]
                        active_idx = torch.nn.functional.pad(active_idx[keep], (0, bucket - n_active), value=-1)
                        finished = active_idx < 0
                        write_idx = torch.where(finished, bs + lane[:bucket], active_idx)
                        valid_lanes = n_active

            col = prompt_len + step
            mask[:, col] = 1
            decode_mask = mask if self.compile_decode else mask[:, :col + 1]
            output = decode(input_ids=tok[:, None], attention_mask=decode_mask, position_ids=next_pos,
                            cache_position=slot, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache, logits = output.past_key_values, output.logits[:, -1, :]
            del output
            slot.add_(1)
            next_pos.add_(1)

        lengths = lengths[:bs].cpu()
        width = int(lengths.max())
        result = {"responses": responses[:bs, :width].cpu(), "response_lengths": lengths}
        if log_probs is not None:
            result["rollout_log_probs"] = log_probs[:bs, :width].cpu()
        if collect_full_log_probs:
            result["rollout_vocab_log_probs"] = full[:bs, :width].cpu()
        return DataProto(batch=TensorDict(result, batch_size=bs))
