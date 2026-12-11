"""Check the resolved ablation configuration and the identity of its clean SFT."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from llm_tokens.chess.rl_identity import (
    BASE, CLEAN_CONFIG_SHA256 as CONFIG_SHA, CLEAN_MODEL_SHA256 as MODEL_SHA, EXPECTED, TM_EXPECTED, input_sha256,
)


ROOT = Path(__file__).resolve().parents[2]
# Direct bytes from the original pilot code.tar.gz (SHA256 a9b08bae96ce883e4cd47ab232debc738d9f21bb8260099113982b045a6b4b96).
SCORER = "rl/verl/reward_function_multiturn.py"
PILOT_SCORING_FILES = {
    "rl/verl/utils/tokenizer.py": "e0454f63a4273a2ff3c3be795882fde3c20434cd4d36b474de71f22b115ea341",
    "rl/verl/utils/__init__.py": "491e8b6c6aa19b06dafcb72e706b1a30e79783d302f7909d3032ae699da8ba9e",
    SCORER: "777342193e54eef43c45465b36010a4acbd2b4671fef669206451cad185cc140",
    "rl/verl/workers/reward_manager/batch.py": "dbdcc39f4443f60eadebbc9130dd9cefce2f9da73410f4bc8e554fdb16932bd5",
    "rl/verl/trainer/ppo/reward.py": "b887c287939511b38a1af07a0293ca3ca056387a7028379cdc61cd5b77532e71",
    "rl/verl/workers/reward_manager/__init__.py": "fffdb47c1e90965c97410e77450cb299a6f5521b403484c6f2d341fafd42cc35",
}
# Hash the generation/tokenizer inputs independently of the full clean SFT archive.
PILOT_TOKENIZER_FILES = {
    "tokenizer.py": "dda54137a071204ac60c2cc0e54d1d5e19c3a59d0e6f42686feea2b03880dc7f",
    "tokenizer_config.json": "26f09fa9282ddfbfbd7c15c8e02ecc2cf9d0c8ca487ec0d49172bdc1a302fd9f",
    "special_tokens_map.json": "803b05e0e15611d8fc9c3c159543939cdacd4bd6f225c6ea64aa5efa888c5e7b",
    "vocab.json": "f2857dc7f704632254b28366c65e1f78f75bbc67b7e84f26d4b88162cf00859d",
    "generation_config.json": "88e97f83ffc635548b6ecaeed1688bf9005dbcb40122d285f084b6cf8f849ea7",
}


def verify_scoring(cfg, sft):
    fn = cfg.custom_reward_function
    if (
        Path(fn.path).resolve() != (ROOT / SCORER).resolve()
        or fn.name != "compute_score_batch"
        or cfg.reward_model.reward_manager != "batch"
        or cfg.reward_model.enable
        or fn.get("reward_kwargs")
        or cfg.reward_model.get("reward_kwargs")
    ):
        raise ValueError("Reward entry point differs from the clean pilot's batch chess scorer")
    if cfg.data.get("tokenizer") is not None or not cfg.data.trust_remote_code:
        raise ValueError("Tokenizer selection differs from the clean SFT")
    for base, pins in ((ROOT, PILOT_SCORING_FILES), (sft, PILOT_TOKENIZER_FILES)):
        for name, digest in pins.items():
            if input_sha256(base / name) != digest:
                raise ValueError(f"Pilot input digest mismatch for {name}")


def verify_config(arm, cfg, sft):
    verify_scoring(cfg, sft)
    actor, model = cfg.actor_rollout_ref.actor, cfg.actor_rollout_ref.model
    if model.get("chess_ablation_arm") != arm:
        raise ValueError(f"Missing or incorrect model.chess_ablation_arm for {arm}")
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
    expected = BASE if arm in TM_EXPECTED else EXPECTED[arm]
    if arm == "B03":
        expected = (*BASE[:2], 64, *BASE[3:])
    if got != expected:
        raise ValueError(f"{arm}: expected {expected}, got {got}")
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
        if input_sha256(sft / name) != expect:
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
