"""Compare the same 50-update windows in weight space and conditional policy space."""

import csv
import json

import numpy as np
import torch
from transformers import AutoTokenizer

from learner_policy import CACHE, OUT, batch, build, examples


@torch.no_grad()
def endpoint(precision, version, activation, contexts):
    run = f"50m_{precision}_lag2"
    folder = OUT / f"{run}_{version}_{activation}"
    chunks = []
    if (folder / "comparisons.csv").is_file():
        archived = json.loads((folder / "contexts.json").read_text())
        assert [r["input_ids"] for r in archived] == [r[1] for r in contexts]
        for i in range(0, len(contexts), 4):
            with np.load(folder / f"t_{i}.npz") as source:
                chunks.append(torch.from_numpy(source["full"]))
    else:
        state = torch.load(
            CACHE / "stage2_learners" / run / f"global_step_{version}/actor/learner.pt",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        assert (state["version"], state["precision"], state["lag"]) == (
            version,
            precision,
            2,
        )
        model = build(f"50m_9.2B_{precision}", precision, activation)
        model.load_state_dict(state["model"], strict=True)
        for i in range(0, len(contexts), 4):
            ids, mask, pos = batch(contexts[i : i + 4])
            logits = model(
                input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False
            ).logits[:, -6:]
            chunks.append(logits.log_softmax(-1))
    return torch.cat(chunks).double().log_softmax(-1)


def main():
    torch.set_num_threads(1)
    rows = []
    changes = {}
    for precision, start, end, activations in [
        ("bf16", 550, 600, ("bf16",)),
        ("nvfp4", 350, 400, ("nvfp4", "bf16")),
    ]:
        tokenizer = AutoTokenizer.from_pretrained(
            CACHE / f"50m_9.2B_{precision}/sft", trust_remote_code=True
        )
        contexts = examples(tokenizer, CACHE / "data/benchmark")
        targets = torch.tensor([t[2] for t in contexts])
        for a in activations:
            x = endpoint(precision, start, a, contexts)
            y = endpoint(precision, end, a, contexts)
            p, q = x.exp(), y.exp()
            kls = (p * (x - y)).sum(-1).mean(-1)
            prob_delta = q - p
            changes[precision, a] = prob_delta
            rows.append(
                dict(
                    precision=precision,
                    start=start,
                    end=end,
                    activations=a,
                    mean_kl=float(kls.mean()),
                    median_puzzle_kl=float(torch.quantile(kls, 0.5)),
                    reverse_kl=float((q * (y - x)).sum(-1).mean()),
                    probability_delta_l2=float(prob_delta.norm()),
                    top1_changes=int((x.argmax(-1) != y.argmax(-1)).sum()),
                    target_dlogp=float(
                        (y - x)[torch.arange(len(targets)), -1, targets].mean()
                    ),
                    puzzles=len(targets),
                    positions=x.size(0) * x.size(1),
                )
            )
    with (OUT / "fifty_update_windows.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    u, v = changes["nvfp4", "nvfp4"].flatten(), changes["nvfp4", "bf16"].flatten()
    result = dict(
        probability_delta_cos=float(u @ v / (u.norm() * v.norm())),
        probability_delta_norm_ratio=float(u.norm() / v.norm()),
    )
    (OUT / "fifty_update_activation_concordance.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(rows, result, flush=True)


if __name__ == "__main__":
    main()
