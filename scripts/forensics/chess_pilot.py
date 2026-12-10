"""One actual chess-reward GRPO update from each SFT, on identical one-move training puzzles."""

import argparse
import json
import logging
import sys

import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, GenerationConfig

from fetch import ROOT, CACHE
from policy_probe import build, batch

sys.path.insert(0, str(CACHE / "s1/rl/verl"))
from reward_function_multiturn import compute_score_batch

OUT = ROOT / "results/forensics"


def run(name, limit, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(CACHE / name / "sft", trust_remote_code=True)
    rows = []
    for r in pq.read_table(CACHE / "data/rl-train.parquet").slice(0, 100).to_pylist():
        if not r["extra_info"]["env_replies"]:
            rows.append(r)
        if len(rows) == 4:
            break
    assert len(rows) == 4
    inputs = [
        (
            r["extra_info"]["PuzzleId"],
            tokenizer.encode(r["prompt"][0]["content"], add_special_tokens=False),
            0,
        )
        for r in rows
    ]
    ids, mask, pos = batch(inputs)
    ids, mask, pos = [x.repeat_interleave(8, dim=0) for x in (ids, mask, pos)]
    prec = name.rsplit("_", 1)[1]
    model = build(name, prec, prec)
    # This single-turn training subset has no opponent reply. <call_env> ends the trajectory.
    torch.manual_seed(42)
    with torch.no_grad():
        result = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=limit,
            generation_config=GenerationConfig(
                do_sample=True,
                top_p=1.0,
                top_k=0,
                temperature=1.0,
                pad_token_id=0,
                eos_token_id=[1, 84],
            ),
            use_cache=True,
            output_scores=True,
            return_dict_in_generate=True,
        )
    responses = result.sequences[:, ids.shape[1] :].clone()
    old = (
        torch.stack(result.scores, dim=1)
        .float()
        .log_softmax(-1)
        .gather(-1, responses[:, :, None])
        .squeeze(-1)
    )
    del result
    valid = torch.ones_like(responses)
    for i, response in enumerate(responses.tolist()):
        for j, token in enumerate(response):
            if token in (0, 1, 84):
                valid[i, j + (token != 0) :] = 0
                break
    texts = [tokenizer.decode(r[v.bool()]) for r, v in zip(responses, valid)]
    repeated = [r for r in rows for _ in range(8)]
    scores = compute_score_batch(
        [r["data_source"] for r in repeated],
        texts,
        [r["reward_model"]["ground_truth"] for r in repeated],
        [r["extra_info"] for r in repeated],
    )
    rew = torch.tensor([s["score"] for s in scores]).reshape(-1, 8)
    adv = ((rew - rew.mean(1, keepdim=True)) / (rew.std(1, keepdim=True) + 1e-6)).reshape(-1, 1)
    seq = torch.cat((ids, responses), 1)
    mask = torch.cat((mask, valid), 1)
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, foreach=False
    )
    deltas = []
    clip = []
    # Eight-row forward chunks, token normalization retained within each 16-trajectory loss group.
    for i in range(0, len(seq), 8):
        sl = slice(i, i + 8)
        pred = model(
            input_ids=seq[sl], position_ids=pos[sl], attention_mask=mask[sl], use_cache=False
        ).logits[:, ids.size(1) - 1 : -1]
        lp = pred.log_softmax(-1).gather(-1, responses[sl, :, None]).squeeze(-1)
        delta = lp - old[sl]
        ratio = delta.clamp(-20, 20).exp()
        a = adv[sl]
        raw = -a * ratio
        clipped = -a * ratio.clamp(0.8, 1.2)
        pg = torch.maximum(raw, clipped)
        pg = torch.where(a < 0, torch.minimum(pg, -3 * a), pg)
        denom = valid[i // 16 * 16 : i // 16 * 16 + 16].sum()
        ((pg * valid[sl]).sum() / (2 * denom)).backward()
        deltas.append(delta.detach()[valid[sl].bool()])
        clip.append((clipped > raw).detach()[valid[sl].bool()])
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    opt.step()
    folder = CACHE / name / "chess_pilot"
    folder.mkdir(exist_ok=True)
    save_file(
        {k: v.detach().contiguous() for k, v in model.named_parameters()},
        folder / "model.safetensors",
    )
    d = torch.cat(deltas).double()
    stats = dict(
        name=name,
        puzzles=[x[0] for x in inputs],
        response_limit=limit,
        policy_tokens=int(valid.sum()),
        at_limit=int((valid.sum(1) == limit).sum()),
        wins=rew.sum(1).tolist(),
        grad=grad,
        k3=(d.expm1() - d).mean().item(),
        clip=torch.cat(clip).float().mean().item(),
    )
    (OUT / f"chess_pilot_{name}.json").write_text(json.dumps(stats, indent=2) + "\n")
    torch.save(
        dict(ids=seq, mask=mask, response_mask=valid, old=old, rewards=rew), folder / "rollouts.pt"
    )
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    logging.getLogger("chess.pgn").setLevel(logging.CRITICAL)
    for name in args.names:
        run(name, args.limit, args.threads)
