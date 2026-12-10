"""The approved seed-42 ablations. Every job inherits the clean pilot stage2.sh."""
import argparse

ROOT = "gs://memorylayers/neon-chess-h100-50m/20261210/ablation-50m-m1m2"
ARMS = {
    "A03": "n4-pg",
    "A04": "n4-token-is",
    "A05": "n4-tis2",
    "A06": "n4-ppo-open-upper",
    "A07": "n4-tis2-exact-sc",
    "A08": "n4-math-ppo",
    "A09": "n4-math64-ppo",
    "A10": "n4-math-tis2",
    "A11": "n4-math64-tis2",
    "A12": "n4-l64-tis2",
    "A13": "n4-fixed-k-ppo",
}
LOSS = {
    "A03": "raw_pg", "A04": "token_is", "A05": "tis2", "A07": "tis2_sc",
    "A10": "tis2", "A11": "tis2", "A12": "tis2",
}


def lag(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return 64 if arm == "A12" else 0


def overrides(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    flags = [f"++actor_rollout_ref.model.chess_ablation_arm={arm}"]
    if arm in LOSS:
        flags.append(f"actor_rollout_ref.actor.policy_loss.loss_mode={LOSS[arm]}")
    if arm == "A06":
        flags.append("actor_rollout_ref.actor.clip_ratio_high=1e10")
    if arm == "A07":
        flags.append("++actor_rollout_ref.rollout.collect_full_log_probs=true")
    if arm in {"A08", "A09", "A10", "A11", "A13"}:
        flags.append("++actor_rollout_ref.model.attn_backend=math")
    if arm in {"A09", "A11"}:
        flags.append("++actor_rollout_ref.model.attn_compute_dtype=fp64")
    if arm == "A13":
        flags.append("++actor_rollout_ref.model.attn_key_extent=2048")
    return flags


def vm_name(arm):
    return f"abl50-{arm.lower()}-{ARMS[arm]}-s42"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("field", choices=("lag", "overrides", "name"))
    args = parser.parse_args()
    if args.field == "overrides":
        print("\n".join(overrides(args.arm)))
    else:
        print(lag(args.arm) if args.field == "lag" else vm_name(args.arm))
