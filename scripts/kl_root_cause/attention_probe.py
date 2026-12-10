"""Localize full-vs-cached score differences on a frozen Stage 1 checkpoint (CPU).

Compare the default CPU dispatch, alternative SDPA backends, and a counterfactual
that calls SDPA with exactly one query and its visible prefix on both paths.
"""

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM

from stage1_source import stage1_projection

FIXTURES = Path(__file__).with_name("b3b4_prefixes.json")
INTERVENTIONS = ("native", "math", "one_query", "attention64", "projection64", "attention64_projection64")
SHAPE_CONTROLS = ("split_queries", "pad_keys")


def prefix_sdpa(native, q, k, v, attn_mask, dropout_p, is_causal, *, trim_keys, **kwargs):
    # Decoder-only. Full causal forward over all queries and a cached forward have
    # identical information at query t. This changes only the reduction/call shape.
    assert dropout_p == 0.0
    qlen, klen = q.size(2), k.size(2)
    assert qlen == 1 or is_causal or attn_mask is not None
    outputs = []
    for i in range(qlen):
        end = klen - qlen + i + 1 if trim_keys else klen
        mask = None if attn_mask is None else attn_mask[:, :, i : i + 1, :end].contiguous()
        if mask is None and is_causal and not trim_keys:
            mask = (torch.arange(klen) <= i)[None, None, None, :]
        outputs.append(
            native(
                q[:, :, i : i + 1].contiguous(),
                k[:, :, :end].contiguous(),
                v[:, :, :end].contiguous(),
                attn_mask=mask,
                is_causal=False,
                **kwargs,
            )
        )
    return torch.cat(outputs, dim=2)


def allowed_mask(q, k, mask, causal):
    row, col = torch.arange(q.size(2))[:, None], torch.arange(k.size(2))[None, :]
    if mask is None:
        return (row >= col if causal else torch.ones_like(row + col, dtype=torch.bool))[None, None].expand(
            q.size(0), 1, -1, -1
        )
    return mask if mask.dtype == torch.bool else mask == 0


def measure(model, prefixes, mode, tail=6):
    width = max(map(len, prefixes))
    ids = torch.tensor([[0] * (width - len(x)) + x for x in prefixes])
    mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in prefixes])
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    phase = "full"
    calls = 0
    first = {}
    diffs = {}

    def compare(tag, x, y):
        d = diffs.setdefault(tag, [0, 0, 0.0, 0.0])
        d[0] += (x != y).sum().item()
        d[1] += x.numel()
        d[2] += (x.double() - y.double()).square().sum().item()
        d[3] += x.double().square().sum().item()

    def aligned(tag, x):
        if phase == "full":
            first[tag] = x.detach().clone()
        elif isinstance(phase, int):
            compare(tag, first[tag][:, phase : phase + 1], x)

    native = F.scaled_dot_product_attention

    def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        nonlocal calls
        layer = calls % len(model.model.layers)
        calls += 1
        if mode in ("one_query", "split_queries"):
            out = prefix_sdpa(
                native, q, k, v, attn_mask, dropout_p, is_causal, trim_keys=mode == "one_query", **kwargs
            )
        elif mode == "pad_keys":
            # Keep Q length native. Make K length identical to the learner's full width.
            # The suffix is entirely invisible, including to single-token cached queries.
            assert dropout_p == 0
            extra = width - k.size(2)
            expanded = attn_mask if attn_mask is not None else allowed_mask(q, k, None, is_causal)
            blocked = False if expanded.dtype == torch.bool else torch.finfo(expanded.dtype).min
            out = native(
                q,
                F.pad(k, (0, 0, 0, extra)),
                F.pad(v, (0, 0, 0, extra)),
                attn_mask=F.pad(expanded, (0, extra), value=blocked),
                is_causal=False,
                **kwargs,
            )
        elif "attention64" in mode:
            cast_mask = (
                attn_mask.double() if attn_mask is not None and attn_mask.is_floating_point() else attn_mask
            )
            out = native(
                q.double(),
                k.double(),
                v.double(),
                attn_mask=cast_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                **kwargs,
            ).to(q.dtype)
        else:
            out = native(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)
        if layer == 0:
            aligned("query", q.transpose(1, 2))
            aligned("attention_output", out.transpose(1, 2))
            allowed = allowed_mask(q, k, attn_mask, is_causal)
            if phase == "full":
                first.update(key=k.clone(), value=v.clone(), allowed=allowed.clone())
            elif isinstance(phase, int):
                end = phase + 1
                prev = first["allowed"][:, :, phase : phase + 1]
                assert not prev[:, :, :, end:].any() and torch.equal(prev[:, :, :, :end], allowed)
                visible = allowed.transpose(2, 3)
                for name, x in [("key", k), ("value", v)]:
                    keep = visible.expand_as(x)
                    compare(name, first[name][:, :, :end][keep], x[keep])
        return out

    linear = F.linear

    def reference_linear(x, w, bias=None):
        if x.dtype != torch.bfloat16:
            return linear(x, w, bias)
        return linear(x.double(), w.double(), None if bias is None else bias.double()).to(x.dtype)

    def record(module, inputs):
        aligned("mlp_down_input", inputs[0])
        aligned("mlp_down_quantized", model._probe_quant(inputs[0], model._act_mode, weight=False))

    with ExitStack() as stack:
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", attention))
        if "projection64" in mode:
            stack.enter_context(patch.object(F, "linear", reference_linear))
        if mode == "math" or "attention64" in mode:
            stack.enter_context(sdpa_kernel(SDPBackend.MATH))
        hook = model.model.layers[0].mlp.down_proj.register_forward_pre_hook(record)
        stack.callback(hook.remove)
        with torch.no_grad():
            full = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits[
                :, -tail:
            ]
            begin = width - tail
            phase = "prefill"
            past = model(
                input_ids=ids[:, :begin],
                attention_mask=mask[:, :begin],
                position_ids=pos[:, :begin],
                use_cache=True,
            ).past_key_values
            steps = []
            for col in range(begin, width):
                phase = col
                out = model(
                    input_ids=ids[:, col : col + 1],
                    attention_mask=mask[:, : col + 1],
                    position_ids=pos[:, col : col + 1],
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                steps.append(out.logits)
    assert calls == (2 + tail) * len(model.model.layers)
    a = torch.cat(steps, dim=1).double().log_softmax(-1)
    b = full.double().log_softmax(-1)
    kl = (a.exp() * (a - b)).sum(-1)
    return kl, diffs, (a - b).abs().max().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--interventions",
        choices=INTERVENTIONS + SHAPE_CONTROLS,
        nargs="+",
        help="override the default six NVFP4 interventions and the native BF16-activation control",
    )
    ap.add_argument("--activations", choices=("nvfp4", "bf16"), nargs="+", default=("nvfp4", "bf16"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    precision = stage1_projection()
    quant = precision.quantize
    prefixes = [r["ids"] for r in json.loads(FIXTURES.read_text())]
    rows = []
    for act in args.activations:
        # Keep the same quantized weights, fused-wrapper topology, and FP32 head for both arms.
        precision.quantize = lambda x, mode, *, weight: quant(x, "nvfp4" if weight else act, weight=weight)
        model = AutoModelForCausalLM.from_pretrained(
            args.checkpoint, local_files_only=True, torch_dtype=torch.float32, attn_implementation="sdpa"
        ).eval()
        precision.prepare_training_model(model, "nvfp4", "adamw")
        model._probe_quant = quant
        model._act_mode = act
        modes = args.interventions or (INTERVENTIONS if act == "nvfp4" else ("native",))
        for mode in modes:
            kls = []
            totals = {}
            max_logprob = 0.0
            for i in range(0, len(prefixes), 4):
                kl, diffs, max_delta = measure(model, prefixes[i : i + 4], mode)
                max_logprob = max(max_logprob, max_delta)
                kls.append(kl)
                for tag, values in diffs.items():
                    old = totals.setdefault(tag, [0] * 4)
                    totals[tag] = [a + b for a, b in zip(old, values)]
            kl = torch.cat(kls)
            row = dict(
                activations=act,
                intervention=mode,
                positions=kl.numel(),
                exact_kl=kl.mean().item(),
                max_abs_logprob_delta=max_logprob,
                p95_kl=torch.quantile(kl, 0.95).item(),
            )
            for tag, (changed, count, delta2, ref2) in totals.items():
                row[tag + "_changed_fraction"] = changed / count
                row[tag + "_rel_l2"] = (delta2 / ref2) ** 0.5
            rows.append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.output.with_suffix(".csv.tmp")
            with tmp.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(args.output)
            print(act, mode, row["exact_kl"], flush=True)
        del model


if __name__ == "__main__":
    main()
