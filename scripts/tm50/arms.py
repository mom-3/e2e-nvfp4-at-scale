"""Launch names and opt-in numerics for the four clean 50M runs."""
import argparse

ROOT = "gs://memorylayers/neon-chess-h100-50m/20261211/tm-50m-ablations"
ARMS = {
    "T01": "n4-decoded-bwd",
    "T02": "n4-act-4over6",
    "T03": "n4-tm-blocks",
    "T04": "n4-tm-full",
    "B01": "n4-attn-bf16",
    "B02": "n4-last2-bf16",
    "B03": "n4-attn-bf16-lag64",
}


def vm_name(arm):
    if arm not in ARMS:
        raise ValueError(f"Unexpected arm {arm!r}")
    return f"tm50-{arm.lower()}"


def lag(arm):
    return 64 if arm == "B03" else 0


def overrides(arm):
    if arm not in ARMS:
        raise ValueError(f"Unexpected arm {arm!r}")
    model = "++actor_rollout_ref.model."
    flags = [model + "chess_ablation_arm=" + arm]
    if arm in ("T01", "T04"):
        flags.append(model + "decoded_backward=true")
    if arm in ("T02", "T04"):
        flags.append(model + "act_four_over_six=true")
    if arm in ("T03", "T04"):
        flags.append(model + "tm_layout=true")
    if arm in ("B01", "B03"):
        flags.append(model + "attn_bf16=true")
    if arm == "B02":
        flags.append(model + "last2_bf16=true")
    if lag(arm):
        flags.append(f"++actor_rollout_ref.rollout.policy_lag={lag(arm)}")
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("field", choices=("name", "slug", "overrides"))
    args = parser.parse_args()
    if args.field == "name":
        print(vm_name(args.arm))
    elif args.field == "slug":
        print(ARMS[args.arm])
    else:
        print("\n".join(overrides(args.arm)))
