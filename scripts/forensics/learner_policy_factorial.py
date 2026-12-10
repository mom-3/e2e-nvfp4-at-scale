"""Cross weight and activation formats on the same two-update production displacements."""

import argparse
import csv
import json
import numpy as np
import torch
from transformers import AutoTokenizer

from learner_policy import CACHE, OUT, batch, build, examples


@torch.no_grad()
def main(step):
    torch.set_num_threads(1)
    run = "50m_nvfp4_lag2"
    name = "50m_9.2B_nvfp4"
    ckpt = torch.load(
        CACHE / "stage2_learners" / run / f"global_step_{step}/actor/learner.pt",
        weights_only=True,
        map_location="cpu",
        mmap=True,
    )
    assert (ckpt["version"], ckpt["precision"], ckpt["lag"]) == (step, "nvfp4", 2)
    tokenizer = AutoTokenizer.from_pretrained(
        CACHE / name / "sft", trust_remote_code=True
    )
    contexts = examples(tokenizer, CACHE / "data/benchmark")
    folder = OUT / f"factorial_{step}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "puzzles.json").write_text(json.dumps([r[0] for r in contexts]) + "\n")
    rows = []
    for w in ("bf16", "nvfp4"):
        for a in ("bf16", "nvfp4"):
            model = build(name, w, a) if w == "bf16" else None
            scores = []
            for tag, state in [
                ("tminus2", ckpt["snapshots"][step - 2]),
                ("t", ckpt["model"]),
            ]:
                if model is not None:
                    model.load_state_dict(state, strict=True)
                chunks = []
                for i in range(0, len(contexts), 4):
                    if model is None:
                        source = OUT / f"{run}_{step}_{a}" / f"{tag}_{i}.npz"
                        with np.load(source) as data:
                            logp = torch.from_numpy(data["full"])
                    else:
                        source = folder / f"{w}_{a}_{tag}_{i}.npy"
                        if not source.is_file():
                            ids, mask, pos = batch(contexts[i : i + 4])
                            logits = model(
                                input_ids=ids,
                                attention_mask=mask,
                                position_ids=pos,
                                use_cache=False,
                            ).logits[:, -6:]
                            with source.with_suffix(".part").open("wb") as file:
                                np.save(
                                    file,
                                    logits.log_softmax(-1).numpy(),
                                    allow_pickle=False,
                                )
                            source.with_suffix(".part").replace(source)
                        logp = torch.from_numpy(np.load(source))
                    chunks.append(logp.double().log_softmax(-1))
                scores.append(torch.cat(chunks))
            x, y = scores
            per_puzzle = (x.exp() * (x - y)).sum(-1).mean(-1)
            rows.append(
                dict(
                    start=step - 2,
                    end=step,
                    weights=w,
                    activations=a,
                    mean_kl=per_puzzle.mean().item(),
                    median_puzzle_kl=torch.quantile(per_puzzle, 0.5).item(),
                    top1_changes=(x.argmax(-1) != y.argmax(-1)).sum().item(),
                    puzzles=len(contexts),
                    positions=x.size(0) * x.size(1),
                )
            )
    with (folder / "full_to_full.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(step, rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int)
    main(parser.parse_args().step)
