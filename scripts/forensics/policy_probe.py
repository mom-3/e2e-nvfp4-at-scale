"""CPU frozen-weight replay and a controlled, one-decision GRPO experiment on chess positions."""

import argparse
import ast
import gc
import json
import sys

import chess
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from fetch import CACHE, ROOT, PRIMARY

sys.path.insert(0, str(CACHE / "s1"))
from llm_tokens.chess import projection_precision as precision

OUT = ROOT / "results/forensics"
ORACLE = precision.quantize


def examples(tokenizer, bench):
    vocab = tokenizer.get_vocab()
    rows = []
    for tier in ("B3", "B4"):
        data = pq.read_table(next(bench.glob("test_" + tier + "*.parquet"))).to_pylist()
        for idx in np.random.default_rng(1729).permutation(len(data)):
            r = data[idx]
            move = chess.Move.from_uci(ast.literal_eval(r["reward_model"]["ground_truth"])[0])
            board = chess.Board(r["extra_info"]["FEN"])
            if board.is_castling(move) or move.promotion:
                continue
            ctx = tokenizer.encode(r["prompt"], add_special_tokens=False)
            if not 25 <= len(ctx) <= 128:
                continue
            piece = board.piece_at(move.from_square).symbol().upper()
            prefix = ["</T>", piece, chess.square_name(move.from_square)]
            if board.is_capture(move):
                prefix.append("x")
            ids = ctx + [vocab[k] for k in prefix]
            rows.append(
                (r["extra_info"]["PuzzleId"], ids, vocab[chess.square_name(move.to_square)])
            )
            if len(rows) == (8 if tier == "B3" else 16):
                break
    assert len(rows) == 16
    return rows[::2] + rows[1::2]


def build(name, w, a):
    # Use NV wrapper with the requested independent operands. CPU fused CUDA ops are absent.
    precision.quantize = lambda tensor, mode, *, weight: ORACLE(
        tensor, w if weight else a, weight=weight
    )
    m = AutoModelForCausalLM.from_pretrained(
        CACHE / name / "sft", torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    precision.prepare_training_model(m, "bf16" if w == a == "bf16" else "nvfp4", "adamw")
    m.eval()
    return m


def batch(rows):
    width = max(len(x[1]) for x in rows)
    ids = torch.tensor([[0] * (width - len(x[1])) + x[1] for x in rows])
    mask = torch.tensor([[0] * (width - len(x[1])) + [1] * len(x[1]) for x in rows])
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    return ids, mask, pos


def last_full(m, rows):
    ids, mask, pos = batch(rows)
    return (
        m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
        .logits[:, -1]
        .log_softmax(-1)
    )


@torch.no_grad()
def replay(m, rows):
    ids, mask, pos = batch(rows)
    # Teacher-force the same six tokens once in a full pass, and once via the KV cache.
    logits = m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, -6:]
    pre = m(
        input_ids=ids[:, :-6], attention_mask=mask[:, :-6], position_ids=pos[:, :-6], use_cache=True
    )
    past = pre.past_key_values
    parts = []
    for col in range(ids.size(1) - 6, ids.size(1)):
        o = m(
            input_ids=ids[:, col : col + 1],
            attention_mask=mask[:, : col + 1],
            position_ids=pos[:, col : col + 1],
            past_key_values=past,
            use_cache=True,
        )
        parts.append(o.logits)
        past = o.past_key_values
    return logits.log_softmax(-1), torch.cat(parts, 1).log_softmax(-1)


def divergence(a, b):
    return (a.exp() * (a - b)).sum(-1).mean().item()


def run(name, bench):
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(CACHE / name / "sft", trust_remote_code=True)
    rows = examples(tok, bench)
    target = torch.tensor([r[2] for r in rows])
    p = name.rsplit("_", 1)[1]
    modes = [("bf16", "bf16"), ("nvfp4", "bf16"), ("bf16", "nvfp4"), ("nvfp4", "nvfp4")]
    outputs = {}
    replay_stats = []
    for w, a in modes:
        m = build(name, w, a)
        both = [replay(m, rows[i : i + 4]) for i in range(0, len(rows), 4)]
        full, kv = map(torch.cat, zip(*both))
        outputs[w, a] = full
        repeated = last_full(m, rows[:4]).detach()
        replay_stats.append(
            dict(
                name=name,
                weight=w,
                activation=a,
                kv_to_full=divergence(kv, full),
                argmax_change=(kv.argmax(-1) != full.argmax(-1)).float().mean().item(),
                same_shape_max=(repeated - full[:4, -1]).abs().max().item(),
                target_prob=full[:, -1].exp().gather(1, target[:, None]).mean().item(),
            )
        )
        del m
        gc.collect()
    for row in replay_stats:
        full = outputs[row["weight"], row["activation"]]
        row["native_to_mode"] = divergence(outputs[p, p], full)
        row["bf_to_mode"] = divergence(outputs["bf16", "bf16"], full)
    pd.DataFrame(replay_stats).to_csv(OUT / f"replay_{name}.csv", index=False)
    m = build(name, p, p)
    with torch.no_grad():
        base = torch.cat([last_full(m, rows[i : i + 4]) for i in range(0, 16, 4)])
    rng = torch.Generator().manual_seed(42)
    actions = torch.multinomial(base[:8].exp(), 8, replacement=True, generator=rng)
    reward = (actions == target[:8, None]).float()
    adv = (reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True) + 1e-6)
    assert adv.abs().sum() > 0
    opt = torch.optim.AdamW(
        m.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, foreach=False
    )
    for i in (0, 4):
        lp = last_full(m, rows[i : i + 4])
        ratios = (lp - base[i : i + 4]).gather(1, actions[i : i + 4]).exp()
        (-ratios * adv[i : i + 4]).mean().div(2).backward()
    grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        updated = torch.cat([last_full(m, rows[i : i + 4]) for i in range(0, 16, 4)])
    folder = CACHE / name / "probe"
    folder.mkdir(exist_ok=True)
    save_file(
        {k: v.detach().contiguous() for k, v in m.named_parameters() if k.endswith("_proj.weight")},
        folder / "model.safetensors",
    )
    # Verify ordinary eager cache invalidation using a newly installed, fresh model.
    fresh = build(name, p, p)
    fresh.load_state_dict(m.state_dict())
    with torch.no_grad():
        parity = (last_full(fresh, rows[:4]) - updated[:4]).abs().max().item()
    score = updated[torch.arange(16), target] - base[torch.arange(16), target]
    stats = dict(
        name=name,
        puzzles=[r[0] for r in rows],
        wins=reward.sum(1).tolist(),
        grad=float(grad),
        fresh_max=parity,
        train_dlogp=float(score[:8].mean()),
        holdout_dlogp=float(score[8:].mean()),
        train_kl=divergence(base[:8], updated[:8]),
        holdout_kl=divergence(base[8:], updated[8:]),
    )
    (OUT / f"update_{name}.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", type=type(ROOT), default=CACHE / "data/benchmark")
    ap.add_argument(
        "--names",
        nargs="+",
        default=[base + "_" + p for base in PRIMARY for p in ("nvfp4", "bf16")],
    )
    args = ap.parse_args()
    for name in args.names:
        run(name, args.benchmark)
