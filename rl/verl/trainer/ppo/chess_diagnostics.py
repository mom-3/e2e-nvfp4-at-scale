"""Metrics over the existing chess GRPO rollouts and validation groups."""

import math

import torch


TIERS = ("B1", "B2", "B3", "B4", "B5")


def importance_metrics(log_ratios):
    log_ratios = log_ratios.flatten().double()
    if not log_ratios.numel():
        return {}
    # Normalize before exponentiation so ESS stays stable even for extreme ratios.
    weights = log_ratios.softmax(dim=0)
    ess = weights.square().sum().reciprocal().item()
    # Schulman k3 on behavior tokens. Cap the whole integrand's input to
    # avoid overflow, and use expm1 to preserve small deviations from zero.
    k3_log_ratios = log_ratios.clamp(max=20.0)
    kl_k3 = (torch.expm1(k3_log_ratios) - k3_log_ratios).clamp_min(0).mean().item()
    return {
        "rollout_corr/kl_k1": -log_ratios.mean().item(),
        "rollout_corr/kl_k3": kl_k3,
        "rollout_corr/ess": ess,
        "rollout_corr/ess_fraction": ess / log_ratios.numel(),
        "rollout_corr/policy_tokens": log_ratios.numel(),
    }


def relative_l2(pairs):
    squared_delta, squared_base = 0.0, 0.0
    for before, after in pairs:
        squared_delta += torch.linalg.vector_norm((after - before).flatten(), dtype=torch.float64).square().item()
        squared_base += torch.linalg.vector_norm(before.flatten(), dtype=torch.float64).square().item()
    return math.sqrt(squared_delta) / max(math.sqrt(squared_base), 1e-12)


def tier_metrics(groups):
    metrics = {}
    overall = [group for tier in TIERS for group in groups.get(tier, [])]
    for tier in ("overall", *TIERS):
        scores = overall if tier == "overall" else groups.get(tier, [])
        prefix = f"val-chess/{tier}"
        metrics[f"{prefix}/puzzles"] = len(scores)
        if scores:
            count = sum(map(len, scores))
            metrics[f"{prefix}/pass@1"] = sum(sum(group) for group in scores) / count
            k = len(scores[0])
            if k > 1 and all(len(group) == k for group in scores):
                metrics[f"{prefix}/pass@{k}"] = sum(max(group) for group in scores) / len(scores)
    return metrics
