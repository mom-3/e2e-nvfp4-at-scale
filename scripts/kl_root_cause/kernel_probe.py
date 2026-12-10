"""Fixed-operand NVFP4 kernel controls. Use the Stage 1 code tree as --source.

CPU exercises the deployed ATen quantizer. CUDA calls the deployed Triton
functions directly so that a compilation or execution failure cannot silently
fall back to eager. All draws are seeded and no checkpoint is required.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


HASHES = {
    "projection_precision.py": "3cf2c2aa9d4a1ab131fc3963c6dd63339efb1d006f65b3209cacee06bcd67be1",
    "triton_quant.py": "25b460f7fa5abc15617bc5afd608d9e5d6c232a27571edcbcd0e85ad736120f6",
}


def mismatches(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


def changed_companions(x):
    # Non-dyadic scaling avoids accidental invariance of E4M3 under powers of two.
    return torch.cat([x[:1], 37 * x[1:]])


def shape_checks(fn, inputs):
    """Feed the exact same row under a different layout, row count and ordering."""
    out = fn(*inputs)
    reverse = torch.arange(len(out) - 1, -1, -1, device=out.device)
    return {
        "repeat": mismatches(out, fn(*inputs)),
        "rows_separately": mismatches(
            out, torch.cat([fn(*(x[i : i + 1] for x in inputs)) for i in range(len(out))])
        ),
        "permuted_rows": mismatches(out[reverse], fn(*(x[reverse] for x in inputs))),
        "changed_companions": mismatches(out[:1], fn(*(changed_companions(x) for x in inputs))[:1]),
        "densely_copied": mismatches(out, fn(*(x.contiguous() for x in inputs))),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, type=Path, help="Stage 1 source root from git e4a0be9 or code.tar.gz"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    root = args.source.resolve()
    for name, expected in HASHES.items():
        if hashlib.sha256((root / "llm_tokens/chess" / name).read_bytes()).hexdigest() != expected:
            parser.error(f"{name} differs from the archived Stage 1 source")
    sys.path.insert(0, str(root))
    from llm_tokens.chess.projection_precision import quantize_eager

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    rng = torch.Generator().manual_seed(2718)
    cuda = device.type == "cuda"
    if cuda:
        if not torch.cuda.is_available():
            parser.error("CUDA was requested and is unavailable")
        from llm_tokens.chess import triton_quant

    def eager(x):
        return quantize_eager(x, "nvfp4", weight=False)

    def active(x):
        return triton_quant.quantize_activation_triton(x, "nvfp4") if cuda else eager(x)

    checks, linear, fused, matrix_control = {}, {}, {}, {}
    # Hidden, attention-output and MLP widths present in the 18 Stage 1 exports.
    for width in (384, 512, 1024, 1536):
        # Non-contiguous channels stress the archived contiguous packing wrapper.
        x = torch.randn(17, 2 * width, generator=rng).to(device=device, dtype=torch.bfloat16)[:, ::2]
        checks[width] = shape_checks(active, (x,))
        # The weight rule deliberately employs one shared outer matrix scale.
        matrix_control[width] = mismatches(
            quantize_eager(x, "nvfp4", weight=True)[:1],
            quantize_eager(changed_companions(x), "nvfp4", weight=True)[:1],
        )
        if cuda:
            checks[width]["eager_oracle"] = mismatches(active(x), eager(x))
        qx = active(x)
        qw = quantize_eager(torch.randn(128, width, generator=rng).to(device), "nvfp4", weight=True)
        # A separate control tests BF16 GEMM algorithm selection at fixed quantized operands.
        mat = F.linear(qx, qw)
        repeated = torch.cat([F.linear(row.unsqueeze(0), qw) for row in qx])
        linear[width] = {"different_bf16_outputs": mismatches(mat, repeated), "elements": mat.numel()}
        if cuda:
            weight = torch.ones(width, dtype=torch.float32, device=device)
            up = torch.randn(x.shape, generator=rng).to(device=device, dtype=torch.bfloat16)
            rms = lambda a: triton_quant.rmsnorm_nvfp4_triton(a, weight, 1e-6)
            glu = triton_quant.swiglu_nvfp4_triton
            for name, fn, inputs in [("rmsnorm", rms, (x,)), ("swiglu", glu, (x, up))]:
                pre, quantized = fn(*inputs)
                fused[f"{width}/{name}"] = {
                    "producer_output": shape_checks(lambda *v: fn(*v)[0], inputs),
                    "quantized_output": shape_checks(lambda *v: fn(*v)[1], inputs),
                    "standalone_quantizer_on_fused_value": mismatches(quantized, active(pre)),
                }
    threshold = torch.zeros(2, 16, dtype=torch.bfloat16, device=device)
    threshold[:, 0] = 6
    threshold[:, 1] = torch.tensor([1.25, 1.2578125], device=device)
    observed = active(threshold)[:, 1].float().tolist()
    report = {
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if cuda else "cpu",
        "seed": 2718,
        "hashes": HASHES,
        "quantizer_bit_mismatches": checks,
        "matrix_scale_positive_control_changed_anchor_elements": matrix_control,
        "fused_bit_mismatches": fused,
        "bf16_linear_shape_effect": linear,
        "threshold_input": threshold[:, 1].float().tolist(),
        "threshold_output": observed,
    }
    print(json.dumps(report, indent=2))
    assert observed == [1.0, 1.5]
    assert all(matrix_control.values())
    assert all(not any(item.values()) for item in checks.values())
    assert all(
        not any(row["producer_output"].values())
        and not any(row["quantized_output"].values())
        and row["standalone_quantizer_on_fused_value"] == 0
        for row in fused.values()
    )


if __name__ == "__main__":
    main()
