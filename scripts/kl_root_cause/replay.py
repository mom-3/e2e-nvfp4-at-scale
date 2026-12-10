"""CPU replay of the Stage 1 HF sampler and learner scoring, with frozen weights.

Example: python scripts/kl_root_cause/replay.py /path/to/exported/sft --output replay.json
Requires CPU PyTorch, Transformers 4.51.3, safetensors and a full git clone.
The eight bundled token lists are the first training rows with 32–128 tokens in
rl-train.parquet (sha256 de8763f8b15759d034a67ae98122ca089ab6ce4e93234087c27c1e66bc9c5f4a).
The checkpoint's tokenizer encoded the joined prompt content with add_special_tokens=False.
"""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers import AutoModelForCausalLM, GenerationConfig

from stage1_source import SOURCE_SHA, stage1_projection

HERE = Path(__file__).resolve().parent


def left_pad(prompts, width):
    ids = torch.zeros(len(prompts), width, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(prompts):
        ids[i, -len(row) :] = torch.tensor(row)
        mask[i, -len(row) :] = 1
    return ids, mask


def learner(model, prompts, actions, mask, width):
    ids, attn = left_pad(prompts, width)
    # Stage 1 learner uses an original left-padded prompt, right-padded response and shifted logits.
    seq = torch.cat([ids, actions], dim=1)
    pos = (attn.cumsum(1) - 1).clamp_min(0)
    pos = torch.cat([pos, pos[:, -1:] + torch.arange(1, actions.size(1) + 1)], dim=1)
    logits = model(seq, attention_mask=torch.cat([attn, mask], 1), position_ids=pos, use_cache=False).logits
    scores = logits[:, width - 1 : -1].float()
    # verl's portable FP32 logprobs_from_logits_v2 does a rowwise logsumexp then gathers.
    return scores - torch.stack([torch.logsumexp(row, dim=-1, keepdim=True) for row in scores])


def prefix_replay(model, prompts, actions, *, cached):
    """Score the same forced tokens either incrementally or by recomputing an entire prefix."""
    ids, attn = left_pad(prompts, max(map(len, prompts)))
    past, scores = None, []
    for step in range(actions.size(1)):
        pos = (attn.long().cumsum(-1) - 1).masked_fill(attn == 0, 1)
        use_last = cached and step > 0
        out = model(
            ids[:, -1:] if use_last else ids,
            attention_mask=attn,
            position_ids=pos[:, -1:] if use_last else pos,
            past_key_values=past,
            use_cache=cached,
            logits_to_keep=1,
        )
        scores.append(out.logits[:, -1].float().log_softmax(-1))
        past = out.past_key_values if cached else None
        ids = torch.cat([ids, actions[:, step : step + 1]], dim=1)
        attn = torch.cat([attn, torch.ones_like(attn[:, :1])], dim=1)
    return torch.stack(scores, dim=1)


def metrics(behavior, target, valid, actions=None):
    # Full-vocabulary expectation conditional on the recorded prefixes. This gives a
    # common set of contexts across precision interventions with no action-sampling noise.
    p, q = behavior[valid].double(), target[valid].double()
    p, q = p.log_softmax(-1), q.log_softmax(-1)
    exact = (p.exp() * (p - q)).sum(dim=-1)
    result = dict(
        contexts=len(exact),
        expected_kl=exact.mean().item(),
        argmax_change=(p.argmax(-1) != q.argmax(-1)).double().mean().item(),
    )
    if actions is not None:
        # Only use sampled k3 when the actions were actually drawn from this behavior.
        chosen = actions[valid].unsqueeze(-1)
        delta = (
            (target[valid].gather(-1, chosen) - behavior[valid].gather(-1, chosen)).double().clamp(max=20)
        )
        result["sampled_k3"] = (torch.expm1(delta) - delta).clamp_min(0).mean().item()
    return result


@torch.no_grad()
def run(args):
    if transformers.__version__ != "4.51.3":
        raise ValueError("Install the Stage 1 transformers==4.51.3 release")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    projection = stage1_projection()
    quantize = projection.quantize
    fixture = json.loads((HERE / "train_prompts.json").read_text())
    prompts = [r["ids"] for r in fixture]
    width = max(map(len, prompts))
    ids, attn = left_pad(prompts, width)
    results = {}
    native = args.precision
    modes = [(native, native)] + [
        m
        for m in [("nvfp4", "nvfp4"), ("nvfp4", "bf16"), ("bf16", "nvfp4"), ("bf16", "bf16")]
        if m != (native, native)
    ]
    for weights, acts in modes:
        model = AutoModelForCausalLM.from_pretrained(
            args.checkpoint, torch_dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
        ).eval()

        def operand(tensor, mode, *, weight):
            return quantize(tensor, weights if weight else acts, weight=weight)

        # Start afresh for each control so weight and activation caches cannot leak across modes.
        with patch.object(projection, "quantize", operand):
            projection.prepare_training_model(
                model, "bf16" if weights == acts == "bf16" else "nvfp4", "adamw"
            )
            if model.config.tie_word_embeddings:
                model.tie_weights()
            is_native = weights == acts == native
            if is_native:
                # CUDATurnRollout.generate_sequences, noncompacted dynamic-cache configuration.
                # This is the first rollout segment. The local worker stops at EOS or <call_env>.
                cfg = GenerationConfig(
                    do_sample=True,
                    temperature=1.0,
                    top_k=0,
                    top_p=1.0,
                    pad_token_id=0,
                    bos_token_id=0,
                    eos_token_id=[1, 84],
                    max_new_tokens=args.tokens,
                )
                out = model.generate(
                    ids,
                    attention_mask=attn,
                    generation_config=cfg,
                    output_scores=True,
                    return_dict_in_generate=True,
                    use_cache=True,
                )
                actions = out.sequences[:, width:]
                behavior = torch.stack(out.scores, dim=1).float().log_softmax(-1)
                stops = (actions == 1) | (actions == 84)
                valid = (stops.cumsum(-1) - stops.long()) == 0
                assert torch.isfinite(behavior[valid]).all() and not (actions[valid] == 0).any()
            # update_policy enters train() with gradients enabled before recording log ratios.
            model.train()
            with torch.enable_grad():
                full = learner(model, prompts, actions, valid.long(), 512).detach()
            model.eval()
            cache = prefix_replay(model, prompts, actions, cached=True)
            name = f"W_{weights}_A_{acts}"
            results[name] = metrics(cache, full, valid)
            if is_native:
                results["generate_vs_forced_cache"] = metrics(behavior, cache, valid, actions)
                # Cached teacher forcing must reproduce the native sampler on these same prefixes.
                assert results["generate_vs_forced_cache"]["expected_kl"] < 1e-9
                results["generate_vs_learner"] = metrics(behavior, full, valid, actions)
                prefill = torch.zeros_like(valid)
                prefill[:, 0] = True
                results["generate_vs_learner_prefill"] = metrics(behavior, full, valid & prefill, actions)
                if (valid & ~prefill).any():
                    results["generate_vs_learner_decode"] = metrics(
                        behavior, full, valid & ~prefill, actions
                    )
                tight = learner(model, prompts, actions, valid.long(), width)
                results["generate_vs_learner_same_prompt_padding"] = metrics(
                    behavior, tight, valid, actions
                )
                full_eval = learner(model, prompts, actions, valid.long(), 512)
                results["full_only_change_left_padding"] = metrics(tight, full_eval, valid)
                results["full_grad_train_vs_nograd_eval"] = metrics(full, full_eval, valid)
                results["full_identical_repeat"] = metrics(
                    full_eval, learner(model, prompts, actions, valid.long(), 512), valid
                )
                # Recomputing every prefix is quadratic in response length; eight decisions cover
                # both prefill and incremental execution without re-running a full game for each token.
                count = min(8, actions.size(1))
                short_actions, short_valid = actions[:, :count], valid[:, :count]
                prefix = prefix_replay(model, prompts, short_actions, cached=False)
                results["generate_vs_uncached_prefix"] = metrics(
                    behavior[:, :count], prefix, short_valid, short_actions
                )
                results["uncached_prefix_vs_learner"] = metrics(prefix, full[:, :count], short_valid)
                # Each call has batch one, zero prompt padding, contiguous position IDs in both paths.
                ca, fu = [], []
                for i, prompt in enumerate(prompts[:2]):
                    ca.append(prefix_replay(model, [prompt], actions[i : i + 1], cached=True))
                    fu.append(
                        learner(model, [prompt], actions[i : i + 1], valid[i : i + 1].long(), len(prompt))
                    )
                results["single_unpadded_cache_vs_full"] = metrics(torch.cat(ca), torch.cat(fu), valid[:2])
        del model
    weights_file = args.checkpoint / "model.safetensors"
    with weights_file.open("rb") as stream:
        weights_sha = hashlib.sha256()
        for part in iter(lambda: stream.read(2**20), b""):
            weights_sha.update(part)
    return dict(
        checkpoint=weights_sha.hexdigest(),
        precision=native,
        torch=torch.__version__,
        transformers=transformers.__version__,
        device="cpu",
        threads=args.threads,
        seed=args.seed,
        source_sha256=SOURCE_SHA,
        prompt_ids=[r["puzzle"] for r in fixture],
        tokens_requested=args.tokens,
        completed_tokens=valid.sum(-1).tolist(),
        actions_sha256=hashlib.sha256(actions.numpy().tobytes()).hexdigest(),
        comparisons=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--precision", choices=["bf16", "nvfp4"], required=True)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)
    else:
        print(report, end="")
