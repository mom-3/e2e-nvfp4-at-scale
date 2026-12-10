"""Dense per-GPU rooflines and exact piecewise-linear reward crossings in inverse bandwidth.

NVIDIA GB300 NVL72 and H100 SXM product tables, per GPU, decimal SI.
The published dense FP4 peak on GB300 is 1080/72 PFLOP/s. BF16 and FP8
sparse rates are divided by two. No H100 FP4 Tensor Core path is assumed.
"""

import argparse
import csv
import itertools
import json
import math
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

# Dense TFLOP/s and HBM TB/s. H100 FP8 peak refers to ordinary native FP8.
SPECS = {
    "GB300": ({16: 2500.0, 8: 5000.0, 4: 15000.0}, 8.0),
    "H100-SXM": ({16: 989.5, 8: 1979.0}, 3.35),
}
BITS = {"BF16": 16, "MXFP8": 8.25, "NVFP4": 4.5}
RECIPES = {"BF16": (16, 16), "F4+B16": (4, 16), "F4+B8-SR": (4, 8), "F4+B4-SR": (4, 4)}


def wire(params, unpacked, fmt, outer_scales=0, residual_bits=16):
    """Ideal block-packed value stream. Padded lanes, if any, belong in params."""
    if fmt == "BF16":
        return 16 * (params - unpacked) + residual_bits * unpacked
    width, block = (4, 16) if fmt == "NVFP4" else (8, 32)
    groups = (params - unpacked + block - 1) // block
    return (
        groups * (width * block + 8)
        + residual_bits * unpacked
        + (32 * outer_scales if fmt == "NVFP4" else 0)
    )


def learner_tokens_s(n, fwd, bwd, peaks, utilization):
    # Forward GEMM and two backward GEMMs (dX, dW), sequential in time.
    seconds = (2 * n / peaks[fwd] + 4 * n / peaks[bwd]) / (utilization * 1e12)
    return 1 / seconds


def decode(n, bits, fp, peaks, hbm, a):
    kv = 2 * a.layers * a.kv_heads * a.head_dim * a.kv_bytes * (a.context + 1)
    # Each batch member reads a cache and writes the new K/V. Weights read once per batch.
    memory = (bits / 8 + a.batch * (kv + a.extra_decode_bytes)) / (
        hbm * 1e12 * a.hbm_util
    )
    gemm = 2 * n / peaks[fp]
    attention = 4 * a.layers * a.query_heads * a.head_dim * a.context / peaks[16]
    compute = a.batch * (gemm + attention) / (1e12 * a.compute_util)
    return {
        "tokens_s": a.batch / max(memory, compute),
        "hbm_seconds": memory,
        "compute_seconds": compute,
        "kv_bytes_per_token": kv,
        "limiting": "HBM" if memory >= compute else "compute",
    }


def interpolate(points, x):
    xs = sorted(points)
    i = bisect_left(xs, x)
    if i < len(xs) and math.isclose(xs[i], x, rel_tol=1e-12, abs_tol=1e-12):
        return points[xs[i]]
    if i and math.isclose(xs[i - 1], x, rel_tol=1e-12, abs_tol=1e-12):
        return points[xs[i - 1]]
    if i == 0 or i == len(xs):
        raise ValueError(f"{x} outside observed range {xs[0]}..{xs[-1]}")
    lo, hi = xs[i - 1 : i + 1]
    return points[lo] + (x - lo) / (hi - lo) * (points[hi] - points[lo])


def at_budget(path, size, steps):
    data = defaultdict(lambda: defaultdict(dict))
    with path.open() as f:
        for r in csv.DictReader(f):
            p = r["precision"]
            if r["size"] != size or p not in steps:
                continue
            lag, s, reward = int(r["lag"]), int(r["step"]), float(r["reward"])
            if lag < 0 or s < 0 or not 0 <= reward <= 1 or s in data[p][lag]:
                raise ValueError(f"Invalid or duplicate curve point {r}")
            data[p][lag][s] = reward
    curves = {}
    for p, target in steps.items():
        curves[p] = {}
        for lag, history in data[p].items():
            # An incomplete high-lag run must not silently widen the measured domain.
            if not min(history) <= target <= max(history):
                raise ValueError(
                    f"{p} lag={lag} has steps {min(history)}..{max(history)}, requested {target}"
                )
            curves[p][lag] = interpolate(history, target)
        if len(curves[p]) < 2:
            raise ValueError(f"{p}: need at least two measured lags at this budget")
    return curves


def crossings(curves, coefficients):
    # x = 1/B with B in decimal Gbit/s. Linear interpolation in lag makes
    # the score difference affine between adjacent knots of either curve.
    knots = {p: [lag / coefficients[p] for lag in curve] for p, curve in curves.items()}
    lo = max(min(v) for v in knots.values())
    hi = min(max(v) for v in knots.values())
    if hi <= lo:
        raise ValueError("No shared bandwidth interval within measured lags")
    cuts = sorted({lo, hi} | {x for vs in knots.values() for x in vs if lo < x < hi})

    def delta(x):
        return interpolate(curves["nvfp4"], x * coefficients["nvfp4"]) - interpolate(
            curves["bf16"], x * coefficients["bf16"]
        )

    def bandwidth(x):
        return 1 / x if x else None  # JSON null is the unbounded high-bandwidth end.

    roots = set()
    intervals = []
    for left, right in itertools.pairwise(cuts):
        yl, yr = delta(left), delta(right)
        if abs(yl) < 1e-14:
            yl = 0.0
        if abs(yr) < 1e-14:
            yr = 0.0
        if yl == 0 and yr != 0:
            roots.add(left)
        if yr == 0 and yl != 0:
            roots.add(right)
        bounds = [left, right]
        if yl * yr < 0:
            x = left + (right - left) * yl / (yl - yr)
            roots.add(x)
            bounds.insert(1, x)
        for l, r in itertools.pairwise(bounds):
            v = delta((l + r) / 2)
            winner = "tie" if abs(v) < 1e-14 else ("nvfp4" if v > 0 else "bf16")
            intervals.append(
                {"low_gbps": bandwidth(r), "high_gbps": bandwidth(l), "winner": winner}
            )
    return {
        "crossings_gbps": [bandwidth(x) for x in sorted(roots, reverse=True)],
        "supported_gbps": [bandwidth(hi), bandwidth(lo)],
        "intervals": list(reversed(intervals)),
    }


def latest_only(curves, coefficients):
    """One transfer in flight, newest available snapshot starts on the next update boundary.

    At d=ceil(transfer_time/update_time), ages cycle d..2d-1. Approximating
    reward by the mean of the measured constant-age scores is a modeling assumption.
    """
    max_period = {p: (max(history) + 1) // 2 for p, history in curves.items()}
    if any(min(curve) > 1 for curve in curves.values()) or min(max_period.values()) < 1:
        raise ValueError("latest-only requires observed support spanning lag 1")
    xmax = min(max_period[p] / c for p, c in coefficients.items())
    cuts = sorted(
        {0.0, xmax}
        | {
            k / c
            for p, c in coefficients.items()
            for k in range(1, max_period[p] + 1)
            if k / c < xmax
        }
    )
    intervals = []
    for left, right in itertools.pairwise(cuts):
        x = (left + right) / 2
        periods = {p: math.ceil(c * x) for p, c in coefficients.items()}
        rewards = {
            p: sum(interpolate(curves[p], lag) for lag in range(d, 2 * d)) / d
            for p, d in periods.items()
        }
        delta = rewards["nvfp4"] - rewards["bf16"]
        winner = "tie" if abs(delta) < 1e-14 else ("nvfp4" if delta > 0 else "bf16")
        intervals.append(
            {
                "low_gbps": 1 / right,
                "high_gbps": 1 / left if left else None,
                "publish_every_steps": periods,
                "projected_rewards": rewards,
                "winner": winner,
            }
        )
    changes = [
        r["low_gbps"]
        for r, n in itertools.pairwise(intervals)
        if r["winner"] != n["winner"]
    ]
    return {
        "crossings_gbps": sorted(changes),
        "supported_gbps": [1 / xmax, None],
        "intervals": list(reversed(intervals)),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument(
        "--params",
        type=int,
        default=50_000_000,
        help="NVFP4 parameters (and BF16 unless overridden)",
    )
    ap.add_argument("--bf16-params", type=int)
    ap.add_argument(
        "--bf16-unpacked",
        type=int,
        default=0,
        help="BF16-arm residual parameters at --residual-bits",
    )
    ap.add_argument(
        "--unpacked",
        type=int,
        default=0,
        help="NV or MX residual parameters at higher precision",
    )
    ap.add_argument("--residual-bits", type=int, default=16)
    ap.add_argument(
        "--outer-scales",
        type=int,
        default=0,
        help="FP32 tensor scales per NVFP4 snapshot",
    )
    ap.add_argument(
        "--copies",
        type=int,
        default=1,
        help="independent copies crossing the same bottleneck",
    )
    ap.add_argument("--compute-util", type=float, default=1.0)
    ap.add_argument("--hbm-util", type=float, default=1.0)
    ap.add_argument(
        "--batch", type=int, default=1, help="concurrent sequences per decode kernel"
    )
    ap.add_argument(
        "--context", type=int, default=512, help="cached tokens read per emitted token"
    )
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--query-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--kv-bytes", type=float, default=2.0)
    ap.add_argument(
        "--extra-decode-bytes",
        type=float,
        default=0.0,
        help="additional HBM bytes per token",
    )
    ap.add_argument(
        "--transport", choices=["fixed-delay", "latest-only"], default="fixed-delay"
    )
    ap.add_argument(
        "--curves",
        type=Path,
        help="size,precision,lag,step,reward CSV from audit3/stage2.py",
    )
    ap.add_argument("--size", default="50m")
    ap.add_argument(
        "--gpu-hours",
        type=float,
        help="total GPU-hour budget per arm, including any specified PT/SFT costs",
    )
    ap.add_argument(
        "--bf16-sunk-hours",
        type=float,
        default=0,
        help="BF16 GPU-hours already spent before RL",
    )
    ap.add_argument(
        "--nvfp4-sunk-hours",
        type=float,
        default=0,
        help="NVFP4 GPU-hours already spent before RL",
    )
    ap.add_argument("--learner-gpus", type=int, default=1)
    ap.add_argument("--rollout-gpus", type=int, default=1)
    ap.add_argument(
        "--train-tokens",
        type=int,
        help="tokens receiving one learner forward and backward per update",
    )
    ap.add_argument(
        "--decode-tokens", type=int, help="total generated tokens per update"
    )
    ap.add_argument(
        "--extra-forward-tokens",
        type=int,
        default=0,
        help="learner/reference forward-only token equivalents",
    )
    ap.add_argument(
        "--prefill-tokens",
        type=int,
        default=0,
        help="rollout forward-only prompt token equivalents",
    )
    ap.add_argument(
        "--overhead-seconds",
        type=float,
        default=0.0,
        help="additional time on the critical path per update",
    )
    ap.add_argument("--backward-recipe", choices=list(RECIPES)[1:], default="F4+B16")
    ap.add_argument(
        "--bf16-seconds", type=float, help="wall seconds per BF16 optimizer step"
    )
    ap.add_argument(
        "--nvfp4-seconds", type=float, help="wall seconds per NVFP4 optimizer step"
    )
    a = ap.parse_args()
    nb = a.params if a.bf16_params is None else a.bf16_params
    if (
        min(
            nb,
            a.params,
            a.batch,
            a.layers,
            a.kv_heads,
            a.query_heads,
            a.head_dim,
            a.copies,
            a.learner_gpus,
            a.rollout_gpus,
            a.residual_bits,
        )
        <= 0
    ):
        ap.error("sizes, counts and widths must be positive")
    if (
        not 0 <= a.bf16_unpacked <= nb
        or not 0 <= a.unpacked <= a.params
        or min(a.context, a.extra_decode_bytes, a.outer_scales, a.kv_bytes) < 0
    ):
        ap.error("invalid residual parameter count, context or byte/scale count")
    if not (0 < a.compute_util <= 1 and 0 < a.hbm_util <= 1):
        ap.error("utilizations must be in (0,1]")
    bits = {
        fmt: wire(
            nb if fmt == "BF16" else a.params,
            a.bf16_unpacked if fmt == "BF16" else a.unpacked,
            fmt,
            a.outer_scales,
            a.residual_bits,
        )
        for fmt in BITS
    }
    out = {
        "payload_bits_per_sync": bits,
        "link_bits_per_publication": {k: v * a.copies for k, v in bits.items()},
        "bf16_to_nvfp4": bits["BF16"] / bits["NVFP4"],
        "devices": {},
    }
    for chip, (peaks, hbm) in SPECS.items():
        learn = {}
        for recipe, (f, b) in RECIPES.items():
            if f not in peaks:
                continue
            n = nb if f == 16 else a.params
            rate = learner_tokens_s(n, f, b, peaks, a.compute_util)
            learn[recipe] = {
                "tokens_s": rate,
                "speedup_vs_bf16": rate
                / learner_tokens_s(nb, 16, 16, peaks, a.compute_util),
            }
        formats = (
            {"BF16": 16} if chip == "H100-SXM" else {"BF16": 16, "MXFP8": 8, "NVFP4": 4}
        )
        roll = {
            fmt: decode(nb if fmt == "BF16" else a.params, bits[fmt], fp, peaks, hbm, a)
            for fmt, fp in formats.items()
        }
        out["devices"][chip] = {
            "dense_tflops": peaks,
            "hbm_tb_s": hbm,
            "learner": learn,
            "decode": roll,
        }
    times = {"bf16": a.bf16_seconds, "nvfp4": a.nvfp4_seconds}
    total_gpus = a.learner_gpus + a.rollout_gpus
    if a.train_tokens is not None or a.decode_tokens is not None:
        if any(t is None or t <= 0 for t in (a.train_tokens, a.decode_tokens)):
            ap.error("provide both positive --train-tokens and --decode-tokens")
        if min(a.extra_forward_tokens, a.prefill_tokens, a.overhead_seconds) < 0 or any(
            t is not None for t in times.values()
        ):
            ap.error(
                "supply nonnegative overheads and either workload counts or measured step times"
            )
        device = out["devices"]["GB300"]
        out["pipeline"] = {}
        for p, recipe in [("bf16", "BF16"), ("nvfp4", a.backward_recipe)]:
            fmt = p.upper()
            fwd = RECIPES[recipe][0]
            n = nb if p == "bf16" else a.params
            fwd_rate = device["dense_tflops"][fwd] * 1e12 * a.compute_util / (2 * n)
            learn = (
                a.train_tokens / device["learner"][recipe]["tokens_s"]
                + a.extra_forward_tokens / fwd_rate
            ) / a.learner_gpus
            rollout = (
                a.decode_tokens / device["decode"][fmt]["tokens_s"]
                + a.prefill_tokens / fwd_rate
            ) / a.rollout_gpus
            times[p] = max(learn, rollout) + a.overhead_seconds
            out["pipeline"][p] = {
                "learner_seconds": learn,
                "rollout_seconds": rollout,
                "step_seconds": times[p],
            }
    if all(v is not None and v > 0 for v in times.values()):
        out["minimum_gbps_to_deliver_every_update"] = {
            p: bits[p.upper()] * a.copies / (1e9 * t) for p, t in times.items()
        }
    if a.curves:
        if any(
            v is None or not math.isfinite(v) or v <= 0
            for v in [*times.values(), a.gpu_hours]
        ):
            ap.error(
                "curves require a positive GPU-hour budget and both step times (measured or from workload counts)"
            )
        sunk = {"bf16": a.bf16_sunk_hours, "nvfp4": a.nvfp4_sunk_hours}
        if any(not 0 <= h <= a.gpu_hours for h in sunk.values()):
            ap.error(
                "each pre-RL GPU-hour cost must be between zero and the total budget"
            )
        rl_hours = {p: a.gpu_hours - h for p, h in sunk.items()}
        steps = {
            p: math.floor(rl_hours[p] * 3600 / (total_gpus * t) + 1e-12)
            for p, t in times.items()
        }
        coefficients = {
            p: bits[p.upper()] * a.copies / (1e9 * t) for p, t in times.items()
        }
        curves = at_budget(a.curves, a.size, steps)
        solve = crossings if a.transport == "fixed-delay" else latest_only
        out["frontier"] = dict(
            transport=a.transport,
            rl_gpu_hours=rl_hours,
            steps=steps,
            lag_times_gbps=coefficients,
            rewards_at_budget=curves,
            **solve(curves, coefficients),
        )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
