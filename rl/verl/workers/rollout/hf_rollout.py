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

import torch
import torch.distributed
from tensordict import TensorDict
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import GenerationConfig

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


class CUDATurnRollout(HFRollout):
    """Generate chess segments with the CUDA KV cache and behavior-token log probabilities."""

    def __init__(self, module, config, *, collect_log_probs=True):
        super().__init__(module, config)
        self.device = next(module.parameters()).device
        self.collect_log_probs = collect_log_probs
        seed = int(config.get("seed", 42))
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.use_static_cache = bool(config.get("use_static_cache", False))
        self.compile_decode = bool(config.get("compile_decode", False))
        self.compact_interval = int(config.get("compact_interval", 0))
        self.compact_min_bucket = int(config.get("compact_min_bucket", 0))  # 0 => auto 3-bucket cap {B, B/2, B/4}
        self.decode_micro_batch_size = int(config.get("decode_micro_batch_size", 128 if (self.use_static_cache or self.compile_decode) else 0))
        self._static_caches = {}
        self._compiled_decode = None
        if self.compile_decode:
            self.use_static_cache = True
            self._compiled_decode = torch.compile(self.module.forward, mode="reduce-overhead", fullgraph=False)

    @torch.no_grad()
    def generate_sequences(self, prompts, *, stop_token_ids, max_tokens, n):
        if n != 1:
            raise ValueError("The chess controller must expand sampling groups")
        pad_id = prompts.meta_info["pad_token_id"]
        stops = list(dict.fromkeys([prompts.meta_info["eos_token_id"], *stop_token_ids]))
        sampling = self.config.val_kwargs if prompts.meta_info.get("validate", False) else self.config
        do_sample = prompts.meta_info.get("do_sample", True)
        kwargs = dict(temperature=float(sampling.temperature), top_k=0, top_p=1.0) if do_sample else {}
        input_ids = prompts.batch["input_ids"].to(self.device)
        attention_mask = prompts.batch["attention_mask"].to(self.device)
        max_tokens = min(max_tokens, int(self.config.max_model_len) - input_ids.size(1))
        if max_tokens < 1:
            raise ValueError("No generation budget remains in the configured model context")

        self.module.eval()
        if self.compile_decode:
            from llm_tokens.chess.projection_precision import refresh_quantized_weights
            refresh_quantized_weights(self.module)
        if self.decode_micro_batch_size > 0 and len(prompts) > self.decode_micro_batch_size:
            chunks = prompts.chunk(chunks=(len(prompts) + self.decode_micro_batch_size - 1) // self.decode_micro_batch_size)
            return DataProto.concat([
                self.generate_sequences(chunk, stop_token_ids=stop_token_ids, max_tokens=max_tokens, n=n)
                for chunk in chunks
            ])
        if self.compact_interval > 0 and max_tokens > self.compact_interval:
            return self._generate_compacted(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pad_id=pad_id,
                stops=stops,
                do_sample=do_sample,
                temperature=float(sampling.temperature) if do_sample else 1.0,
                max_tokens=max_tokens,
            )

        gen_cfg_kwargs = dict(do_sample=do_sample, pad_token_id=pad_id, eos_token_id=stops, **kwargs)
        if self.use_static_cache:
            gen_cfg_kwargs["cache_implementation"] = "static"
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.cuda.set_rng_state(self.generator.get_state(), self.device)
            output = self.module.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                generation_config=GenerationConfig(**gen_cfg_kwargs),
                max_new_tokens=max_tokens, output_scores=self.collect_log_probs, return_dict_in_generate=True, use_cache=True,
            )
            self.generator.set_state(torch.cuda.get_rng_state(self.device))

        responses = output.sequences[:, input_ids.size(1):]
        stop_mask = torch.isin(responses, torch.tensor(stops, device=self.device))
        positions = torch.arange(responses.size(1), device=self.device)
        lengths = torch.where(stop_mask, positions + 1, responses.size(1)).amin(dim=1)
        result = {"responses": responses.cpu(), "response_lengths": lengths.cpu()}
        if self.collect_log_probs:
            scores = torch.stack(output.scores, dim=1).float()
            log_probs = scores.log_softmax(-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
            result["rollout_log_probs"] = log_probs.cpu()
        return DataProto(batch=TensorDict(result, batch_size=len(prompts)))

    @staticmethod
    def _next_bucket(n_active: int, max_bucket: int, min_bucket: int) -> int:
        bucket = max(1, min_bucket)
        while bucket < n_active and bucket < max_bucket:
            bucket *= 2
        return min(bucket, max_bucket)

    def _get_or_create_static_cache(self, batch_size: int, max_cache_len: int):
        from transformers.cache_utils import StaticCache
        key = (batch_size, max_cache_len)
        cache = self._static_caches.get(key)
        if cache is None:
            cache = StaticCache(
                config=self.module.config,
                max_batch_size=batch_size,
                max_cache_len=max_cache_len,
                device=self.device,
                dtype=torch.bfloat16,
            )
            self._static_caches[key] = cache
        else:
            cache.reset()
        return cache

    @staticmethod
    def _compact_static_cache(src_cache, dst_cache, keep_indices: torch.Tensor, seq_len: int):
        """Copy live KV rows into a smaller power-of-2 bucket StaticCache."""
        n_live = keep_indices.numel()
        for layer_idx in range(len(src_cache.key_cache)):
            dst_cache.key_cache[layer_idx][:n_live, :, :seq_len, :].copy_(
                src_cache.key_cache[layer_idx].index_select(0, keep_indices)[:, :, :seq_len, :]
            )
            dst_cache.value_cache[layer_idx][:n_live, :, :seq_len, :].copy_(
                src_cache.value_cache[layer_idx].index_select(0, keep_indices)[:, :, :seq_len, :]
            )

    @torch.no_grad()
    def _generate_compacted(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pad_id: int,
        stops: list[int],
        do_sample: bool,
        temperature: float,
        max_tokens: int,
    ) -> DataProto:
        """KV-cached decode with power-of-2 / halving batch-size bucketing compaction.

        Only compacts when active rows <= cur_bucket // 2, padding to the next power-of-2
        bucket (down to compact_min_bucket). Composes cleanly with StaticCache + compile_decode
        (CUDA Graphs) by bounding captured decode graphs to at most log2(B) fixed shapes.
        """
        bs = input_ids.size(0)
        prompt_len = input_ids.size(1)
        max_cache_len = int(self.config.max_model_len) if self.use_static_cache else (prompt_len + max_tokens)
        device = self.device
        stop_tensor = torch.tensor(stops, device=device, dtype=input_ids.dtype)
        responses = torch.full((bs, max_tokens), pad_id, device=device, dtype=input_ids.dtype)
        lengths = torch.full((bs,), max_tokens, device=device, dtype=torch.long)
        log_probs = torch.zeros((bs, max_tokens), device=device, dtype=torch.float32) if self.collect_log_probs else None

        cur_bucket = self._next_bucket(bs, max(bs, 16), 16) if self.compile_decode else bs
        if cur_bucket > bs:
            pad_rows = cur_bucket - bs
            input_ids = torch.cat([input_ids, torch.full((pad_rows, prompt_len), pad_id, device=device, dtype=input_ids.dtype)], dim=0)
            attention_mask = torch.cat([attention_mask, torch.zeros((pad_rows, prompt_len), device=device, dtype=attention_mask.dtype)], dim=0)
            active_idx = torch.cat([torch.arange(bs, device=device), torch.full((pad_rows,), -1, device=device, dtype=torch.long)], dim=0)
            finished_local = torch.cat([torch.zeros(bs, device=device, dtype=torch.bool), torch.ones(pad_rows, device=device, dtype=torch.bool)], dim=0)
        else:
            active_idx = torch.arange(bs, device=device)
            finished_local = torch.zeros(bs, device=device, dtype=torch.bool)
        steps_run = 0

        if self.use_static_cache:
            past_key_values = self._get_or_create_static_cache(cur_bucket, max_cache_len)
            cur_mask = torch.zeros((cur_bucket, max_cache_len), device=device, dtype=attention_mask.dtype)
            cur_mask[:, :prompt_len] = attention_mask
            prefill_pos = torch.arange(prompt_len, device=device)
        else:
            past_key_values = None
            cur_mask = attention_mask
            prefill_pos = None

        with torch.random.fork_rng(devices=[device.index]):
            torch.cuda.set_rng_state(self.generator.get_state(), device)
            if self.use_static_cache:
                out = self.module(
                    input_ids=input_ids,
                    attention_mask=cur_mask[:, :prompt_len],
                    past_key_values=past_key_values,
                    cache_position=prefill_pos,
                    use_cache=True,
                )
            else:
                out = self.module(input_ids=input_ids, attention_mask=cur_mask, use_cache=True)
                past_key_values = out.past_key_values
            logits = out.logits[:, -1, :]

            for step in range(max_tokens):
                steps_run = step + 1
                scaled = logits.float() / temperature if do_sample else logits.float()
                lp = scaled.log_softmax(-1)
                if do_sample:
                    next_tok = torch.multinomial(lp.exp(), 1).squeeze(-1)
                else:
                    next_tok = lp.argmax(-1)

                still_live = ~finished_local
                safe_idx = active_idx.clamp_min(0)
                responses[safe_idx, step] = torch.where(still_live, next_tok, responses[safe_idx, step])
                if log_probs is not None:
                    chosen_lp = lp.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
                    log_probs[safe_idx, step] = torch.where(still_live, chosen_lp, log_probs[safe_idx, step])

                hit_stop = torch.isin(next_tok, stop_tensor) & still_live
                lengths[safe_idx] = torch.where(hit_stop, step + 1, lengths[safe_idx])
                finished_local = finished_local | hit_stop

                if step + 1 >= max_tokens:
                    break

                cur_seq_len = prompt_len + step + 1

                # Power-of-2 / halving bucket compaction: only compact when active <= cur_bucket // 2
                # Default 3-bucket cap {B, B/2, B/4} bounds CUDA Graphs to at most 3 shapes.
                if (step + 1) % self.compact_interval == 0:
                    n_active = int((~finished_local).sum().item())
                    if n_active == 0:
                        break
                    min_b = self.compact_min_bucket if self.compact_min_bucket > 0 else max(8, bs // 4)
                    new_bucket = self._next_bucket(n_active, cur_bucket, min_b)
                    if new_bucket < cur_bucket and n_active <= cur_bucket // 2:
                        keep = (~finished_local).nonzero(as_tuple=True)[0]
                        pad_n = new_bucket - n_active
                        new_active_idx = torch.full((new_bucket,), -1, device=device, dtype=active_idx.dtype)
                        new_active_idx[:n_active] = active_idx[keep]
                        new_next_tok = torch.full((new_bucket,), pad_id, device=device, dtype=next_tok.dtype)
                        new_next_tok[:n_active] = next_tok[keep]
                        new_finished = torch.ones((new_bucket,), device=device, dtype=torch.bool)
                        new_finished[:n_active] = False

                        if self.use_static_cache:
                            dst_cache = self._get_or_create_static_cache(new_bucket, max_cache_len)
                            self._compact_static_cache(past_key_values, dst_cache, keep, cur_seq_len - 1)
                            past_key_values = dst_cache
                            new_mask = torch.zeros((new_bucket, max_cache_len), device=device, dtype=cur_mask.dtype)
                            new_mask[:n_active, :cur_seq_len] = cur_mask[keep, :cur_seq_len]
                            cur_mask = new_mask
                        else:
                            if pad_n > 0:
                                keep_padded = torch.cat([keep, keep[:1].expand(pad_n)], dim=0)
                            else:
                                keep_padded = keep
                            past_key_values.batch_select_indices(keep_padded)
                            cur_mask = cur_mask[keep_padded]

                        active_idx = new_active_idx
                        next_tok = new_next_tok
                        finished_local = new_finished
                        cur_bucket = new_bucket

                if self.use_static_cache:
                    cur_mask[:, cur_seq_len - 1] = 1
                    cache_pos = torch.tensor([cur_seq_len - 1], device=device, dtype=torch.long)
                    decode_fn = self._compiled_decode if self._compiled_decode is not None else self.module
                    out = decode_fn(
                        input_ids=next_tok.unsqueeze(-1),
                        attention_mask=cur_mask,
                        past_key_values=past_key_values,
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                else:
                    cur_mask = torch.cat(
                        [cur_mask, torch.ones((cur_mask.size(0), 1), device=device, dtype=cur_mask.dtype)],
                        dim=1,
                    )
                    out = self.module(
                        input_ids=next_tok.unsqueeze(-1),
                        attention_mask=cur_mask,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = out.past_key_values
                logits = out.logits[:, -1, :]

            self.generator.set_state(torch.cuda.get_rng_state(device))

        actual_steps = min(steps_run, int(lengths.max().item()))
        responses = responses[:, :actual_steps]
        lengths = lengths.clamp_max(actual_steps)
        result = {"responses": responses.cpu(), "response_lengths": lengths.cpu()}
        if log_probs is not None:
            result["rollout_log_probs"] = log_probs[:, :actual_steps].cpu()
        return DataProto(batch=TensorDict(result, batch_size=bs))
