"""Behavior-defining identity for chess GRPO checkpoints, independent of launcher arm dispatch."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path


CLEAN_MODEL_SHA256 = "980f2d0c0345208b7daad8c9edfef5df99050d5bd6501d9aeb236c0e67b0af81"
CLEAN_CONFIG_SHA256 = "78f2e4a772426f3ca9d4d6ba025168b1a01fc5fcd2ba0faf30e4fe68fbdb0bca"
# (loss mode, high clip, behavior lag, SDPA backend, attention arithmetic, key extent, full behavior vocabulary)
BASE = ("vanilla", 0.2, 0, "native", "native", 0, False)
EXPECTED = {
    "A03": ("raw_pg", *BASE[1:]),
    "A04": ("token_is", *BASE[1:]),
    "A05": ("tis2", *BASE[1:]),
    "A06": ("vanilla", 1e10, *BASE[2:]),
    "A07": ("tis2_sc", *BASE[1:-1], True),
    "A08": ("vanilla", 0.2, 0, "math", "native", 0, False),
    "A09": ("vanilla", 0.2, 0, "math", "fp64", 0, False),
    "A10": ("tis2", 0.2, 0, "math", "native", 0, False),
    "A11": ("tis2", 0.2, 0, "math", "fp64", 0, False),
    "A12": ("tis2", 0.2, 64, *BASE[3:]),
    "A13": ("vanilla", 0.2, 0, "math", "native", 2048, False),
}
NATIVE_ATTENTION = {"backend": "native", "compute_dtype": "native", "key_extent": 0}
PROJECTION_OPTIONS = ("decoded_backward", "act_four_over_six", "tm_layout", "attn_bf16", "last2_bf16")
TM_EXPECTED = {
    "T01": (True, False, False, False, False),
    "T02": (False, True, False, False, False),
    "T03": (False, False, True, False, False),
    "T04": (True, True, True, False, False),
    "B01": (False, False, False, True, False),
    "B02": (False, False, False, False, True),
    "B03": (False, False, False, True, False),
}


def projection_options(config):
    options = {key: config.get(key, False) for key in PROJECTION_OPTIONS}
    if any(type(value) is not bool for value in options.values()):
        raise ValueError(f"Projection options must be booleans: {options}")
    return options


def treatment_sha256(identity):
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


@lru_cache(maxsize=64)
def _file_digest(path, inode, size, mtime_ns, ctime_ns):
    # Stat arguments invalidate the process-local cache if an input is replaced or modified.
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def input_sha256(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _file_digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _attention(cfg):
    record = {
        "backend": cfg.get("attn_backend", "native"),
        "compute_dtype": cfg.get("attn_compute_dtype", "native"),
        "key_extent": cfg.get("attn_key_extent", 0),
    }
    tiling = cfg.get("attn_decode_tiling", "pilot")
    if tiling not in ("pilot", "bounded") or (tiling == "bounded" and record["backend"] != "math"):
        raise ValueError(f"Unsupported decode tiling {tiling!r} for {record['backend']} attention")
    if tiling != "pilot":
        record["decode_tiling"] = tiling
    return record


def checkpoint_identity(config):
    """Derive treatment from the resolved actor/rollout/ref config and hash the actual ablation SFT."""
    model, rollout = config.model, config.rollout
    actor, ref = config.get("actor", {}), config.get("ref", {})
    arm = model.get("chess_ablation_arm")
    loss = actor.get("policy_loss", {}).get("loss_mode", "vanilla")
    clip = actor.get("clip_ratio", 0.2)
    attention = _attention(model)
    identity = {
        "schema": 2,
        "arm": arm,
        "precision": model.forward_precision,
        "rollout_precision": rollout.get("forward_precision") or model.forward_precision,
        "backward_precision": model.get("backward_precision", "fp32"),
        "loss_mode": loss,
        "clip_ratio_low": clip if actor.get("clip_ratio_low") is None else actor.get("clip_ratio_low"),
        "clip_ratio_high": clip if actor.get("clip_ratio_high") is None else actor.get("clip_ratio_high"),
        "clip_ratio_c": actor.get("clip_ratio_c", 3.0),
        "tis_cap": 2 if loss in ("tis2", "tis2_sc") else None,
        "lag": rollout.get("policy_lag", 0),
        "attention": attention,
        "ref_attention": _attention(ref),
        "attn_decode_tiling": attention.get("decode_tiling", "pilot"),
        "ref_attn_decode_tiling": ref.get("attn_decode_tiling", "pilot"),
        "collect_full_log_probs": rollout.get("collect_full_log_probs", False),
        "rope_theta": model.get("rope_theta"),
        "rollout_seed": rollout.get("seed", 42),
    }
    options = projection_options(model)
    if any(options.values()) or arm in TM_EXPECTED:
        identity.update({key: options[key] for key in PROJECTION_OPTIONS[:3]})
        identity.update({key: options[key] for key in PROJECTION_OPTIONS[3:] if options[key] or arm in ("B01", "B02", "B03")})
    if arm is not None:
        settings = (
            loss,
            identity["clip_ratio_high"],
            identity["lag"],
            attention["backend"],
            attention["compute_dtype"],
            attention["key_extent"],
            identity["collect_full_log_probs"],
        )
        expected_settings = BASE if arm in TM_EXPECTED else EXPECTED.get(arm)
        if arm == "B03":
            expected_settings = (*BASE[:2], 64, *BASE[3:])
        expected_options = TM_EXPECTED.get(arm, (False,) * len(PROJECTION_OPTIONS))
        if settings != expected_settings or tuple(options.values()) != expected_options:
            raise ValueError(f"Configured ablation {arm} disagrees with its approved treatment: {settings}, {options}")
        required = {
            "precision": "nvfp4",
            "rollout_precision": "nvfp4",
            "backward_precision": "bf16",
            "ref_attention": NATIVE_ATTENTION,
            "rope_theta": 1_000_000,
            "clip_ratio_low": 0.2,
            "clip_ratio_c": 3.0,
            "rollout_seed": 42,
        }
        for key, value in required.items():
            if identity[key] != value:
                raise ValueError(f"{arm} expected {key}={value!r}, found {identity[key]!r}")
        for name, expected in (
            ("model.safetensors", CLEAN_MODEL_SHA256),
            ("config.json", CLEAN_CONFIG_SHA256),
        ):
            digest = input_sha256(Path(model.path) / name)
            if digest != expected:
                raise ValueError(f"Clean SFT SHA-256 mismatch for {name}")
            identity["sft_weights_sha256" if name.endswith(".safetensors") else "sft_config_sha256"] = digest
    return identity


def validate_checkpoint_identity(state, config, *, expected_step=None):
    """Check the checkpoint against the requested treatment before applying any saved state."""
    expected = checkpoint_identity(config)
    if expected_step is not None and state["version"] != expected_step:
        raise ValueError(f"Checkpoint step {state['version']} differs from requested step {expected_step}")
    saved = state.get("treatment_identity")
    current_format = "treatment_identity" in state or "treatment_sha256" in state
    if current_format:
        if not isinstance(saved, dict) or state.get("treatment_sha256") != treatment_sha256(saved):
            raise ValueError("Checkpoint treatment identity SHA-256 is missing or inconsistent")
        comparable = saved
        if saved.get("schema") == 1 and saved.get("arm") is None and expected["arm"] is None:
            # Historical, untagged schema-1 runs predate the tiling switch and always used pilot.
            comparable = dict(saved, schema=2, attn_decode_tiling="pilot", ref_attn_decode_tiling="pilot")
        if treatment_sha256(comparable) != treatment_sha256(expected):
            raise ValueError(
                f"Checkpoint treatment differs from configured run ({saved.get('arm')} vs {expected['arm']})"
            )
    elif (
        expected["arm"] is not None
        or any(expected.get(key, False) for key in PROJECTION_OPTIONS)
        or expected["loss_mode"] in ("raw_pg", "token_is", "tis2", "tis2_sc")
        or expected["clip_ratio_high"] == 1e10
        or expected["attention"] != NATIVE_ATTENTION
    ):
        raise ValueError("Ablations require an explicit checkpoint treatment identity and digest")
    # Keep old native archives usable when no ablation is requested. Always verify any stored fields.
    legacy_defaults = {
        "rollout_precision": state["precision"],
        "attention": NATIVE_ATTENTION,
        "ref_attention": NATIVE_ATTENTION,
    }
    for key in (
        "lag",
        "precision",
        "rollout_precision",
        "attention",
        "ref_attention",
        "loss_mode",
        "backward_precision",
    ):
        if key in state:
            actual = state[key]
        elif not current_format and key in legacy_defaults:
            actual = legacy_defaults[key]
        elif not current_format and key in ("loss_mode", "backward_precision"):
            continue
        else:
            raise ValueError(f"Missing checkpoint identity field {key}")
        if actual != expected[key]:
            raise ValueError(f"Checkpoint {key}={actual!r} differs from configured {expected[key]!r}")
    return expected
