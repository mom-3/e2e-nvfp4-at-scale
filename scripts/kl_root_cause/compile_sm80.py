"""Inspect the Stage 1 activation quantization kernels' generated SM80 code without a GPU.

Pass the extracted archive's llm_tokens/chess/triton_quant.py. This uses the
installed Triton compiler and ptxas, and never launches the kernel.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

ARCHIVED_SHA256 = "25b460f7fa5abc15617bc5afd608d9e5d6c232a27571edcbcd0e85ad736120f6"


def inspect_kernel(kernel, types, blocks, aligned, float_min):
    # M is the launch grid only. K and the row strides are runtime parameters.
    signature = dict(zip(kernel.arg_names, [*types, "constexpr", "constexpr"], strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(types) if t != "fp32"} if aligned else {}
    ir = ASTSource(kernel, signature, {"NUM_BLOCKS": blocks, "FLT_MIN": float_min}, attrs=attrs)
    obj = triton.compile(
        ir, target=GPUTarget("cuda", 80, 32), options={"num_warps": 4 if blocks <= 64 else 8}
    )
    body = obj.asm["ptx"].split(".visible .entry", 1)[1].split(".file", 1)[0]
    body = "\n".join(
        line.split("//")[0].strip() for line in body.splitlines() if not line.lstrip().startswith(".loc")
    )
    registers = sorted(
        set(re.findall(r"%(?:[a-z_]+\.[xyz]|clock(?:64)?|globaltimer|laneid|warpid|smid)\b", body))
    )
    stores = sorted(set(re.findall(r"\bst\.global[\w.]*", body)))
    forbidden = re.findall(r"\b(?:atom|red\.global|cvt\.rs)\.[\w.]*|%nctaid\.[xyz]|%clock(?:64)?\b", body)
    assert registers == ["%ctaid.x", "%tid.x"] and not forbidden and stores
    assert "cvt.rni." in body and "cvt.rn.bf16" in body
    assert obj.asm["cubin"][:4] == b"\x7fELF"
    return dict(
        kernel=kernel.__name__,
        num_blocks=blocks,
        divisible_by_16=aligned,
        registers=registers,
        global_stores=stores,
        e4m3_round_nearest_integer=True,
        bf16_round_nearest=True,
        atomics_or_stochastic_rounding=False,
        cubin_assembled=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kernel", type=Path)
    args = ap.parse_args()
    if hashlib.sha256(args.kernel.read_bytes()).hexdigest() != ARCHIVED_SHA256:
        ap.error("kernel source differs from the Stage 1 archived source")
    spec = importlib.util.spec_from_file_location("stage1_triton_quant", args.kernel.resolve())
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    cases = [
        (mod._nvfp4_act_kernel, ["*bf16"] * 2 + ["i32"] * 3, [384, 512, 1024, 1536]),
        (mod._swiglu_nvfp4_kernel, ["*bf16"] * 4 + ["i32"] * 5, [1024, 1536]),
        (
            mod._rmsnorm_nvfp4_kernel,
            ["*bf16", "*fp32", "*bf16", "*bf16", "i32", "fp32", "i32", "i32", "i32"],
            [128, 384, 512],
        ),
    ]
    rows = []
    for kernel, types, widths in cases:
        for blocks in sorted({triton.next_power_of_2(k // 16) for k in widths}):
            represented_widths = [k for k in widths if triton.next_power_of_2(k // 16) == blocks]
            for aligned in (False, True):
                rows.append(
                    dict(
                        widths=represented_widths,
                        **inspect_kernel(kernel, types, blocks, aligned, mod._FLT_MIN),
                    )
                )
    print(
        json.dumps(
            dict(
                source_sha256=ARCHIVED_SHA256,
                target="sm_80",
                triton=triton.__version__,
                torch=torch.__version__,
                compiled_specializations=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
