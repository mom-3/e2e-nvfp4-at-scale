"""Compare how broadly layer-0 MLP activity and per-channel contributions are distributed."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

from fetch import CACHE
from saved_mlp_activity import ORACLE, activation, build, examples, forward_provenance
from saved_learner import OUT, read_checkpoint


def metrics(energy, channel_count):
    # Unit energy proportional to squared product activation, optionally weighted by
    # squared output-column norm. This latter statistic sums individual contributions
    # and deliberately omits cross-channel dot products.
    fractions = (energy / energy.sum()).sort(descending=True).values
    cumulative = fractions.cumsum(0)
    return dict(
        largest=fractions[0].item(),
        top16=fractions[:16].sum().item(),
        bottom353=fractions[-353:].sum().item(),
        participation=1 / fractions.square().sum().item(),
        used90=int(torch.searchsorted(cumulative, 0.9)) + 1,
        used99=int(torch.searchsorted(cumulative, 0.99)) + 1,
        median_token_participation=channel_count.median().item(),
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run, precision, version, state = read_checkpoint(args.checkpoint)
    name = f"50m_9.2B_{precision}"
    out = OUT / run / f"global_step_{version}"
    (out / "layer0_module.json").write_text(json.dumps(forward_provenance(), indent=2) + "\n")
    tokenizer = AutoTokenizer.from_pretrained(CACHE / name / "sft", trust_remote_code=True)
    contexts = examples(tokenizer, CACHE / "data/benchmark")
    model = build(name, precision, precision)
    rows = []
    for stage in ["sft", "learner"]:
        if stage == "learner":
            model.load_state_dict(state["model"], strict=True)
        raw, decoded = activation(model, contexts, precision)
        weight = ORACLE(model.model.layers[0].mlp.down_proj.weight, precision, weight=True)
        for scope, e in [
            ("raw_product", raw.double().square()),
            ("decoded_product", decoded.double().square()),
            (
                "individual_output_terms",
                decoded.double().square() * weight.double().square().sum(0),
            ),
        ]:
            totals = e.sum(1)
            per_token = totals.square() / e.square().sum(1)
            rows.append(
                dict(
                    stage=stage,
                    scope=scope,
                    tokens=len(totals),
                    runs=run,
                    **metrics(e.sum(0), per_token),
                    zero_fraction=(e == 0).double().mean().item(),
                )
            )
    pd.DataFrame(rows).to_csv(out / "mlp_concentration.csv", index=False)


if __name__ == "__main__":
    main()
