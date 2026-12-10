"""Attribute CUDA gradient variation using the exact operator inputs and upstream gradient of a real actor update."""

import argparse
import functools
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F


def pack(t):
    # Preserve the logical values, physical strides and alignment/offset separately.
    return {"value": t.detach().contiguous().cpu(), "stride": t.stride(), "offset": t.storage_offset()}


def unpack(record):
    value = record["value"]
    stride, offset = record["stride"], record["offset"]
    length = offset + 1 + sum((n - 1) * s for n, s in zip(value.shape, stride))
    base = torch.empty(length, dtype=value.dtype, device="cuda")
    view = base.as_strided(value.shape, stride, offset)
    if any(s == 0 and n > 1 for n, s in zip(value.shape, stride)):
        # Expanded masks map duplicate positions into the same storage location.
        index = tuple(slice(0, 1) if s == 0 else slice(None) for s in stride)
        view[index].copy_(value[index])
    else:
        view.copy_(value)
    return view


def capture_operators(directory, layers):
    directory.mkdir(parents=True, exist_ok=False)
    seen = {"sdpa": 0, "embedding": 0}
    original_sdpa, original_embedding = F.scaled_dot_product_attention, F.embedding
    def wrap(kind, operator):
        @functools.wraps(operator)
        def capture(*args, **kw):
            out = operator(*args, **kw)
            if not out.requires_grad:
                return out
            seen[kind] += 1
            wanted = layers if kind == "sdpa" else 1
            if seen[kind] != wanted:
                return out
            from torch.utils._pytree import tree_map
            packed = tree_map(lambda x: pack(x) if torch.is_tensor(x) else x, (args, kw))
            def save_dy(grad):
                torch.save({"arguments": packed, "dy": pack(grad)}, directory / (kind+".pt"))
            out.register_hook(save_dy)
            return out
        return capture
    F.scaled_dot_product_attention = wrap("sdpa", original_sdpa)
    F.embedding = wrap("embedding", original_embedding)


def run(directory, repeats, deterministic):
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=False)
    from torch.utils._pytree import tree_map
    result = {}
    for kind, operator in (("sdpa", F.scaled_dot_product_attention), ("embedding", F.embedding)):
        fixture = torch.load(directory / (kind+".pt"), map_location="cpu", weights_only=True)
        arg,kw = tree_map(lambda x: unpack(x) if isinstance(x,dict) and "value" in x else x,
                          fixture["arguments"], is_leaf=lambda x: isinstance(x,dict) and "value" in x)
        inputs = arg[:3] if kind == "sdpa" else (arg[1],)
        for tensor in inputs:
            tensor.requires_grad_()
        upstream = unpack(fixture["dy"])
        runs = []
        for _ in range(repeats):
            out = operator(*arg,**kw)
            gradients = torch.autograd.grad(out, inputs, grad_outputs=upstream)
            runs.append([hashlib.sha256(g.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                         for g in gradients])
        result[kind] = {"input_shapes": [list(x.shape) for x in inputs], "grad_hashes": runs,
                        "unique_by_operand": [len(set(col)) for col in zip(*runs)]}
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repeats", type=int,default=5)
    parser.add_argument("--deterministic",action="store_true")
    args=parser.parse_args()
    print(json.dumps(run(args.directory, args.repeats, args.deterministic), indent=2))
