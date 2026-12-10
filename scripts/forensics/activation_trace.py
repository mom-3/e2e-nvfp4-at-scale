"""Locate divergence by layer on identical teacher-forced tokens in full and KV forward paths."""

import pandas as pd
import torch
from transformers import AutoTokenizer

from policy_probe import OUT, CACHE, build, examples, replay, ORACLE


def run():
    torch.set_num_threads(1)
    name = "50m_9.2B_nvfp4"
    tok = AutoTokenizer.from_pretrained(CACHE / name / "sft", trust_remote_code=True)
    rows = examples(tok, CACHE / "data/benchmark")
    output = []
    for act in ("bf16", "nvfp4"):
        m = build(name, "nvfp4", act)
        bins = {}
        handles = []
        for layer, block in enumerate(m.model.layers):
            for site, module in [
                ("attn_input", block.self_attn.q_proj),
                ("mlp_product", block.mlp.down_proj),
            ]:
                key = (layer, site)
                bins[key] = []

                def hook(mod, inputs, key=key):
                    x = inputs[0].detach()[:, -6:].clone()
                    q = ORACLE(x, act, weight=False)
                    bins[key].append((x, q))

                handles.append(module.register_forward_pre_hook(hook))
        tallies = {}
        for i in range(0, len(rows), 4):
            replay(m, rows[i : i + 4])
            for key, values in bins.items():
                assert len(values) == 8
                for j, label in [(0, "pre"), (1, "post")]:
                    full = values[0][j].float()
                    kv = torch.cat([v[j] for v in values[2:]], dim=1).float()
                    totals = tallies.setdefault((*key, label), [0.0, 0.0, 0, 0])
                    totals[0] += (kv - full).double().square().sum().item()
                    totals[1] += full.double().square().sum().item()
                    totals[2] += (kv != full).sum().item()
                    totals[3] += full.numel()
                values.clear()
        for h in handles:
            h.remove()
        for (layer, site, label), (delta, base, changed, n) in tallies.items():
            output.append(
                dict(
                    activation=act,
                    layer=layer,
                    site=site,
                    where=label,
                    relative_l2=(delta / base) ** 0.5,
                    changed=changed / n,
                )
            )
    pd.DataFrame(output).to_csv(OUT / "activation_trace.csv", index=False)


if __name__ == "__main__":
    run()
