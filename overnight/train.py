"""Single-host PyTorch/XLA pilot trainer shared by all experiment cells."""

import argparse
import collections
from pathlib import Path
import json
import os
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_map
from transformers import Qwen3Config, Qwen3ForCausalLM

from .lag import Lag
from .precision import MODES, install
from .prepare import VOCAB, digest
from .rollout import log_probs, rollout
from .storage import Storage


SEED = 1642
GROUP = 8
CONTEXT = 384
SFT_CONTEXT = 448
ADAM = {"lr": 3e-4, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01,
        "foreach": False, "fused": False}


class Device:
    def __init__(self, backend):
        self.mesh = None
        self.xla = None
        self.device = torch.device("cpu")
        if backend in ("xla", "xla-cpu"):
            import torch_xla
            from torch_xla import backends, runtime
            from torch_xla.distributed.spmd import Mesh, mark_sharding

            runtime.use_spmd()
            backends.set_mat_mul_precision("highest")
            count = runtime.global_runtime_device_count()
            expected = "TPU" if backend == "xla" else "CPU"
            if runtime.device_type() != expected or count != 4:
                raise RuntimeError(f"Expected 4 {expected} devices, found {count} {runtime.device_type()} devices")
            self.xla = torch_xla
            self.device = torch_xla.device()
            self.mesh = Mesh(np.arange(count), (count,), ("data",))
            self.mark_sharding = mark_sharding

    def tensor(self, array):
        value = torch.as_tensor(array).to(self.device)
        if self.mesh is not None:
            if value.shape[0] % 4:
                raise ValueError("Batch size must be a multiple of four")
            self.mark_sharding(value, self.mesh, ("data",) + (None,) * (value.ndim - 1))
        return value

    def sync(self):
        if self.xla is not None:
            self.xla.sync()


class Model(torch.nn.Module):
    def __init__(self, mode, vocab, tiny=False):
        super().__init__()
        # Common initialization for the scratch model and the expanded SFT vocabulary.
        torch.manual_seed(SEED)
        hidden, layers, heads, head_dim = (32, 1, 2, 16) if tiny else (512, 6, 4, 128)
        self.network = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 3,
            num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=heads,
            head_dim=head_dim, tie_word_embeddings=True, attention_dropout=0.,
            max_position_embeddings=1024, rope_theta=1_000_000, use_cache=False, attn_implementation="eager",
        ))
        install(self.network, mode)

    def forward(self, tokens, at=None):
        width = tokens.shape[1]
        pos = torch.arange(width, device=tokens.device)
        blocked = pos[:, None] < pos[None, :]
        # Data is right-padded. Real positions cannot attend to any padding.
        causal = torch.zeros((1, 1, width, width), dtype=torch.bfloat16, device=tokens.device)
        causal = causal.masked_fill(blocked, torch.finfo(torch.bfloat16).min)
        state = self.network.model(
            input_ids=tokens, attention_mask=causal, position_ids=pos.unsqueeze(0), use_cache=False,
        ).last_hidden_state
        if at is not None:
            state = state.gather(1, at[:, None, None].expand(-1, 1, state.size(-1))).squeeze(1)
        return self.network.lm_head(state)


def cpu_state(data):
    return tree_map(lambda value: value.detach().cpu() if isinstance(value, torch.Tensor) else value, data)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def update(model, optimizer, loss, device):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if any(p.dtype != torch.float32 or p.grad is None or p.grad.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("FP32 master or gradient invariant violated")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False, error_if_nonfinite=True)
    optimizer.step()
    device.sync()
    if any(v.dtype != torch.float32 for state in optimizer.state.values()
           for k, v in state.items() if k in ("exp_avg", "exp_avg_sq")):
        raise RuntimeError("FP32 AdamW state invariant violated")


def model_and_state(mode, stage, parent, device, tiny):
    vocab = 81 if stage == "pretrain" else len(VOCAB)
    model = Model(mode, vocab, tiny)
    if stage != "pretrain":
        state = load(parent.get("model.pt"))
        if stage == "sft":
            for key in ("network.model.embed_tokens.weight", "network.lm_head.weight"):
                target = model.state_dict()[key].clone()
                target[:81] = state[key]
                state[key] = target
        model.load_state_dict(state, strict=True)
    return model.to(device.device)


def run_pretrain(model, data, step, device, tiny):
    width, batch = (32, 4) if tiny else (1024, 32)
    # Consecutive deterministic packed windows. The extra label supplies the final target.
    start = step * width * batch
    count = width * batch + 1
    if start + count > len(data):
        raise ValueError("Clean pretrain token budget is too short")
    tokens = device.tensor(np.asarray(data[start:start + count - 1], dtype=np.int64).reshape(batch, width))
    labels = device.tensor(np.asarray(data[start + 1:start + count], dtype=np.int64).reshape(batch, width))
    return F.cross_entropy(model(tokens).flatten(0, 1), labels.flatten())


def sft_arrays(examples, width):
    policy, active = [], []
    for ids, mask in examples:
        ids, mask = ids[:width], mask[:width]
        if not any(mask[1:]) or ids[-1] != VOCAB["<eos>"]:
            continue
        policy.append(ids + [0] * (width - len(ids)))
        active.append(mask + [False] * (width - len(mask)))
    if not policy:
        raise RuntimeError("No fully supervised SFT examples within context cap")
    return np.asarray(policy, dtype=np.int64), np.asarray(active, dtype=np.bool_)


def run_sft(model, data, step, device, tiny):
    tokens, labels = data
    batch = 4 if tiny else 16
    order = np.random.default_rng(SEED + (step * batch // len(tokens))).permutation(len(tokens))
    offset = step * batch % len(tokens)
    chosen = order[(np.arange(batch) + offset) % len(tokens)]
    target = device.tensor(np.where(labels[chosen, 1:], tokens[chosen, 1:], -100))
    logits = model(device.tensor(tokens[chosen, :-1]))
    return F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-100)


def actor_name(version):
    return f"actor-{version:04}.pt"


def rl_loss(batch, scores, current, reference, device):
    tokens, mask, allowed, behavior = batch
    by_group = scores.reshape(-1, GROUP)
    advantages = (by_group - by_group.mean(axis=1, keepdims=True)) / (
        by_group.std(axis=1, ddof=1, keepdims=True) + 1e-6
    )
    adv = device.tensor(advantages.reshape(-1))[:, None]
    new = log_probs(current, tokens, allowed)
    with torch.no_grad():
        anchor = log_probs(reference, tokens, allowed)
    diff = (new - behavior).clamp(-20, 20)
    ratio = diff.exp()
    loss = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
    ref_diff = (anchor - new).clamp(-20, 20)
    kl = ref_diff.exp() - ref_diff - 1
    count = mask.sum().clamp(min=1)
    result = ((loss + .001 * kl) * mask).sum() / count
    stats = {
        "mixed_groups": int(np.count_nonzero(by_group.std(axis=1))),
        "clip_fraction": (((ratio < .8) | (ratio > 1.2)) * mask).sum() / count,
        "max_policy_delta": torch.where(mask, (new - behavior).abs(), 0.).max(),
        "kl": (kl * mask).sum() / count,
    }
    return result, stats


def check_behavior(batch, model):
    tokens, mask, allowed, behavior = batch
    with torch.no_grad():
        saved = log_probs(model, tokens, allowed)
        error = torch.where(mask, (saved - behavior).abs(), 0.).max().item()
    if error > 2e-3 or not np.isfinite(error):
        raise RuntimeError(f"Rollout behavior-log-prob mismatch: {error}")


def eval_rl(model, path, device, tiny):
    evaluation = json.loads(path.read_text())
    groups = collections.defaultdict(list)
    for item in evaluation:
        if len(item["prompt"]) <= 288 and len(item["line"]) <= 7:
            groups[item["tier"]].append(item)
    results = {}
    for tier, rows in sorted(groups.items()):
        rows.sort(key=lambda item: item["id"])
        prompts = rows[:(1 if tiny else 4)]
        batch = [item for item in prompts for _ in range(GROUP)]
        _, scores, _ = rollout(model, batch, range(SEED, SEED + len(batch)), device, CONTEXT, thought_limit=12)
        scores = scores.reshape(len(prompts), GROUP)
        results[tier] = {"prompts": len(prompts), "pass_at_1": float(scores.mean()),
                         "pass_at_8": float(scores.max(axis=1).mean())}
    return results


def run(args):
    args.verify_hash = digest(args.data / "manifest.json")
    store = Storage(args.local, args.remote)
    parent = Storage(args.parent_local, args.parent_remote) if args.parent_local else None
    signature = {"manifest": args.verify_hash, "stage": args.stage, "mode": args.mode,
                 "lag": args.lag, "steps": args.steps, "tiny": args.tiny, "backend": args.backend,
                 "code": os.getenv("OVERNIGHT_CODE_SHA256")}
    if store.has("done.json"):
        done = store.read_json("done.json")
        if done["run"] != signature:
            raise RuntimeError("Completed run metadata does not match requested cell")
        print("RESULT " + json.dumps(done), flush=True)
        return
    device = Device(args.backend)
    model = model_and_state(args.mode, args.stage, parent, device, args.tiny)
    optimizer = torch.optim.AdamW(model.parameters(), capturable=device.mesh is not None, **ADAM)
    lag = Lag(args.lag)
    previous = -1
    totals = collections.Counter()
    if store.has("progress.pt"):
        progress = load(store.get("progress.pt", refresh=True))
        if progress["run"] != signature:
            raise RuntimeError("Checkpoint metadata does not match requested cell")
        model.load_state_dict(progress["model"])
        optimizer.load_state_dict(progress["optimizer"])
        previous = progress["version"]
        totals.update(progress["totals"])
        print(f"Resuming {args.stage} at learner version {previous}", flush=True)
    start = max(0, previous)
    if args.stage == "pretrain":
        data = np.load(args.data / "pretrain.npy", mmap_mode="r", allow_pickle=False)
    elif args.stage == "sft":
        data = sft_arrays(json.loads((args.data / "sft.json").read_text()), SFT_CONTEXT)
    else:
        data = json.loads((args.data / "rl.json").read_text())
        ref = model_and_state(args.mode, args.stage, parent, device, args.tiny).requires_grad_(False)
        shadow = Model(args.mode, len(VOCAB), args.tiny).to(device.device).requires_grad_(False) if args.lag else None
        if previous < 0 and args.lag:
            store.checkpoint(actor_name(0), cpu_state(model.state_dict()))
    run_started = time.monotonic()
    last_durable = start
    for step in range(start, args.steps):
        if args.stage == "pretrain":
            loss = run_pretrain(model, data, step, device, args.tiny)
        elif args.stage == "sft":
            loss = run_sft(model, data, step, device, args.tiny)
        else:
            version = lag.actor(step)
            actor = model
            if version != step:
                actor = shadow
                actor.load_state_dict(load(store.get(actor_name(version))))
            rng = np.random.default_rng(SEED + step)
            group_n = 1 if args.tiny else 4
            selected = rng.choice(len(data), size=group_n, replace=False)
            prompts = [data[index] for index in selected for _ in range(GROUP)]
            seeds = rng.integers(2 ** 48, size=len(prompts))
            batch, scores, metrics = rollout(actor, prompts, seeds, device, CONTEXT)
            if step == start or step == args.lag + 1:
                check_behavior(batch, actor)
            loss, stats = rl_loss(batch, scores, model, ref, device)
            totals.update(metrics)
            totals["lag_sum"] += step - version
            totals["mixed_groups"] += stats["mixed_groups"]
            values = torch.stack((stats["clip_fraction"], stats["kl"], stats["max_policy_delta"])).detach().cpu().tolist()
            totals["clip_fraction_sum"] += values[0]
            totals["kl_sum"] += values[1]
            totals["max_policy_delta"] = max(totals["max_policy_delta"], values[2])
        value = float(loss.detach().item())
        if not np.isfinite(value):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        update(model, optimizer, loss, device)
        totals["loss_sum"] += value
        totals["updates"] += 1
        version = step + 1
        if args.stage == "rl" and args.lag:
            store.checkpoint(actor_name(version), cpu_state(model.state_dict()))
        interval = 4 if args.stage == "rl" else 16
        if version % interval == 0 or version == args.steps:
            payload = {"run": signature, "version": version, "model": cpu_state(model.state_dict()),
                       "optimizer": cpu_state(optimizer.state_dict()), "totals": dict(totals)}
            store.checkpoint("progress.pt", payload)
            if args.stage == "rl" and args.lag:
                for retired in range(lag.actor(last_durable), lag.actor(version)):
                    store.drop(actor_name(retired))
            last_durable = version
            print(f"{args.stage} {args.mode} S={args.lag} updates={version} loss={value:.6f}", flush=True)
    result = {"run": signature, "metrics": dict(totals), "segment_seconds": round(time.monotonic() - run_started, 1)}
    if args.stage == "rl":
        result["evaluation"] = eval_rl(model, args.data / "evaluation.json", device, args.tiny)
    else:
        store.checkpoint("model.pt", cpu_state(model.state_dict()))
    store.json("done.json", result)
    print("RESULT " + json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pretrain", "sft", "rl"))
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--lag", type=int, choices=(0, 4, 16), default=0)
    parser.add_argument("--backend", choices=("cpu", "xla", "xla-cpu"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--remote")
    parser.add_argument("--parent-local", type=Path)
    parser.add_argument("--parent-remote")
    parser.add_argument("--tiny", action="store_true", help="CPU smoke-test parameters")
    args = parser.parse_args()
    if args.steps < 1 or (args.stage != "rl" and args.lag) or (args.stage != "pretrain" and args.parent_local is None):
        parser.error("Invalid stages, steps, lag, or parent")
    if args.tiny and args.backend == "xla":
        parser.error("Tiny mode is only for CPU smoke tests")
    run(args)


if __name__ == "__main__":
    main()
