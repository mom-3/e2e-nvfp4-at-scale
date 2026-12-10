"""Reconcile W&B step metrics, archive lineage, token parsing and historical movement bounds."""

import collections
import hashlib
import json
import logging

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from fetch import ROOT, CACHE

OUT = ROOT / "results/forensics"


def main():
    torch.set_num_threads(1)
    h = pd.read_pickle(CACHE / "histories.pkl")
    h = h[h.stage == 1].set_index(["name", "step"])
    inventory = []
    for r in json.loads((CACHE / "wandb/runs.json").read_text()):
        hist = (CACHE / "wandb" / r["id"] / "history.jsonl").read_text().splitlines()
        agree = 0
        differ = 0
        outside = 0
        if r["group"] == "stage1-sync-rl":
            name = r["name"].removeprefix("s1rl_")
            local = h.loc[name].to_dict(orient="index")
            for line in hist:
                row = json.loads(line)
                if row["_step"] not in local:
                    outside += int(row["_step"] != 0)
                    continue
                for k in row.keys() & local[row["_step"]].keys():
                    if not (k.startswith("actor/") or k.startswith("rollout_corr/")):
                        continue
                    x = local[row["_step"]][k]
                    agree += int(np.isclose(row[k], x, rtol=1e-6, atol=1e-8))
                    differ += int(not np.isclose(row[k], x, rtol=1e-6, atol=1e-8))
        inventory.append(
            dict(
                id=r["id"],
                name=r["name"],
                group=r["group"],
                rows=len(hist),
                scalar_agreements=agree,
                scalar_disagreements=differ,
                beyond_endpoint=outside,
                keys=" ".join(r["keys"]),
            )
        )
    pd.DataFrame(inventory).to_csv(OUT / "wandb_inventory.csv", index=False)
    out = []
    for f in sorted((OUT / "weights").glob("*_pt_sft.csv")):
        d = pd.read_csv(f)
        name = d.name.iloc[0]
        weights = load_file(CACHE / name / "sft/model.safetensors")
        # HF tied exports store the shared matrix once. Verify the norm matches named_parameters.
        if json.loads((CACHE / name / "sft/config.json").read_text())["tie_word_embeddings"]:
            assert sum(k in weights for k in ["lm_head.weight", "model.embed_tokens.weight"]) == 1
        initial = (
            sum(
                torch.linalg.vector_norm(t, dtype=torch.float64).item() ** 2
                for t in weights.values()
            )
            ** 0.5
        )
        drift = h.loc[name]["actor/weight_drift_rel_l2"].to_numpy()
        upper = np.expm1(np.log1p(drift).sum())
        lo = np.exp(np.log1p(-drift).sum())
        noise = np.sqrt(d.after_err2.sum())
        out.append(
            dict(
                name=name,
                initial_norm=initial,
                projection_norm=np.sqrt(d.after_w2.sum()),
                noise_norm=noise,
                relative_endpoint_upper=upper,
                delta_over_noise_upper=initial * upper / noise,
                absolute_step_lower=initial * lo * drift.mean(),
                absolute_step_upper=initial * (1 + upper) * drift.mean(),
            )
        )
    pd.DataFrame(out).to_csv(OUT / "drift_bounds.csv", index=False)

    logging.disable(logging.CRITICAL)
    tok = AutoTokenizer.from_pretrained(CACHE / "50m_9.2B_nvfp4/sft", trust_remote_code=True)
    checksum_counts = {}
    for key in ("tokenizer.py", "vocab.json", "tokenizer_config.json"):
        checksum_counts[key] = dict(
            collections.Counter(
                hashlib.sha256(f.read_bytes()).hexdigest() for f in CACHE.glob("*/sft/" + key)
            )
        )
    report = {"tokenizer_sha256": checksum_counts}
    for key, paths in [
        ("train", [CACHE / "data/rl-train.parquet"]),
        ("benchmark", sorted((CACHE / "data/benchmark").glob("*.parquet"))),
    ]:
        replies = collections.Counter()
        sample = []
        for p in paths:
            table = pq.read_table(p)
            extras = table.column("extra_info").to_pylist()
            for r in extras:
                replies.update(r["env_replies"])
            if key == "train":
                for r in table.take(
                    np.random.default_rng(17).choice(len(extras), 1024, replace=False)
                ).to_pylist():
                    prompt = r["prompt"][0]["content"]
                    decoded = tok.encode(prompt, add_special_tokens=False)
                    forced = tok.custom_tokenizer.encode(prompt, force_lan=True)[1:-1]
                    sample.append((decoded != forced, len(decoded) - len(forced)))
        bad, empty = 0, 0
        for word, count in replies.items():
            actual = tok.encode(word, add_special_tokens=False)
            forced = tok.custom_tokenizer.encode(word, force_lan=True)[1:-1]
            bad += (actual != forced) * count
            empty += (not actual) * count
        report[key] = dict(
            env_occurrences=sum(replies.values()),
            unique_replies=len(replies),
            differing_from_lan=bad,
            empty=empty,
        )
        if sample:
            report[key]["prompt_sample"] = [
                len(sample),
                sum(i for i, _ in sample),
                sum(j != 0 for _, j in sample),
                min(j for _, j in sample),
            ]
    (OUT / "token_audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
