"""Check the resolved ablation configuration and the identity of its clean SFT."""

import argparse
import hashlib
from pathlib import Path

from omegaconf import OmegaConf

# Independent specification of the launch manifest. Each tuple is (loss, high
# clip, lag, attention backend, compute dtype, key extent, collect vocabulary).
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
MODEL_SHA = "980f2d0c0345208b7daad8c9edfef5df99050d5bd6501d9aeb236c0e67b0af81"
CONFIG_SHA = "78f2e4a772426f3ca9d4d6ba025168b1a01fc5fcd2ba0faf30e4fe68fbdb0bca"


def verify_config(arm, cfg, sft):
    actor, model = cfg.actor_rollout_ref.actor, cfg.actor_rollout_ref.model
    rollout = cfg.actor_rollout_ref.rollout
    got = (
        actor.policy_loss.loss_mode,
        actor.clip_ratio_high,
        rollout.policy_lag,
        model.get("attn_backend", "native"),
        model.get("attn_compute_dtype", "native"),
        model.get("attn_key_extent") or 0,
        rollout.get("collect_full_log_probs", False),
    )
    if got != EXPECTED[arm]:
        raise ValueError(f"{arm}: expected {EXPECTED[arm]}, got {got}")
    ref = cfg.actor_rollout_ref.ref
    assert ref.get("attn_backend", "native") == "native" and not ref.get("attn_key_extent")
    assert ref.get("attn_compute_dtype", "native") == "native"
    assert Path(model.path).resolve() == sft.resolve()
    assert (model.forward_precision, rollout.forward_precision, model.backward_precision) == (
        "nvfp4",
        "nvfp4",
        "bf16",
    )
    assert model.rope_theta == 1000000 and not model.use_remove_padding
    assert rollout.name == "hf" and rollout.mode == "sync" and rollout.interactive_mode.enable
    assert rollout.calculate_log_probs and actor.use_rollout_log_probs
    assert (rollout.n, rollout.seed, cfg.data.seed, rollout.temperature, rollout.top_p, rollout.top_k) == (
        8,
        42,
        42,
        1.0,
        1.0,
        -1,
    )
    assert not rollout.use_static_cache and not rollout.compile_decode and rollout.compact_interval == 0
    assert (
        cfg.data.train_batch_size,
        cfg.data.val_batch_size,
        rollout.response_length,
        rollout.max_model_len,
    ) == (16, 32, 1024, 2048)
    assert (
        actor.ppo_epochs,
        actor.ppo_mini_batch_size,
        actor.ppo_micro_batch_size_per_gpu,
        actor.loss_micro_batch_size,
    ) == (1, 16, 16, 16)
    assert (actor.clip_ratio_low, actor.clip_ratio_c, actor.loss_agg_mode) == (0.2, 3.0, "token-mean")
    assert cfg.algorithm.adv_estimator == "grpo" and cfg.algorithm.norm_adv_by_std_in_grpo
    assert actor.use_kl_loss and actor.kl_loss_type == "low_var_kl" and actor.kl_loss_coef == 0.001
    assert actor.entropy_coeff == 0 and actor.optim.lr == 1e-5 and not cfg.algorithm.use_kl_in_reward
    assert cfg.trainer.total_training_steps == 600 and cfg.trainer.test_freq == cfg.trainer.save_freq == 50


def verify_sft(sft):
    from llm_tokens.chess.rope import assert_rotary_config
    import torch
    from transformers import AutoModelForCausalLM

    for name, expect in (("model.safetensors", MODEL_SHA), ("config.json", CONFIG_SHA)):
        digest = hashlib.sha256()
        with (sft / name).open("rb") as handle:
            for block in iter(lambda: handle.read(1048576), b""):
                digest.update(block)
        if digest.hexdigest() != expect:
            raise ValueError(f"Clean SFT digest mismatch for {name}")
    model = AutoModelForCausalLM.from_pretrained(sft, torch_dtype=torch.float32, attn_implementation="sdpa")
    assert_rotary_config(model, 1_000_000)
    assert model.config.vocab_size == 85 and not model.config.tie_word_embeddings
    assert model.config.num_hidden_layers == 12 and all(p.dtype == torch.float32 for p in model.parameters())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=EXPECTED, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sft", type=Path, required=True)
    opts = parser.parse_args()
    verify_config(opts.arm, OmegaConf.load(opts.config), opts.sft)
    verify_sft(opts.sft)
    print(f"CPU_CONFIG_AND_CLEAN_SFT_OK {opts.arm} {MODEL_SHA}", flush=True)
