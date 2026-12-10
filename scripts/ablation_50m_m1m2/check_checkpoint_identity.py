"""Round-trip all eleven real Hydra ablation configurations through learner and evaluator identity checks."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from omegaconf import OmegaConf, open_dict
import torch

from check_cpu import composed_matrix
from llm_tokens.chess.attention_ablation import AttentionOptions
from llm_tokens.chess.rl_identity import checkpoint_identity, treatment_sha256, validate_checkpoint_identity
from scripts.chess_grpo import eval_full_benchmark as benchmark
from verl.workers.local_chess_workers import LocalChessWorkerGroup


def raises_identity(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Accepted an incompatible learner")


def tiny_worker(config):
    worker = object.__new__(LocalChessWorkerGroup)
    worker.config = config
    worker.treatment_identity = checkpoint_identity(config)
    worker.attention_options = AttentionOptions.from_config(config.model)
    worker.ref_attention_options = AttentionOptions.from_config(config.ref)
    worker.lag = config.rollout.policy_lag
    worker.rollout_precision = config.rollout.forward_precision
    worker.version = 50
    worker.model = torch.nn.Linear(1, 1, bias=False)
    worker.optimizer = torch.optim.AdamW(worker.model.parameters())
    worker.scheduler = torch.optim.lr_scheduler.ConstantLR(worker.optimizer)
    worker.rollout = SimpleNamespace(generator=torch.Generator().manual_seed(42))
    worker.validation_rng = worker.rollout.generator.get_state()
    worker.diagnostics = False
    worker.snapshots = {i: worker._model_state() for i in range(51)} if worker.lag else {}
    return worker


def check(sft):
    configs = dict(composed_matrix(sft))
    paths, weights, identities = {}, {}, {}
    with TemporaryDirectory() as tmp:
        for arm, cfg in configs.items():
            worker = tiny_worker(cfg.actor_rollout_ref)
            path = Path(tmp) / arm / "global_step_50"
            worker.save_checkpoint(path / "actor", None, 50)
            weights[arm] = worker.model.weight.detach().clone()
            paths[arm] = path
            state = torch.load(path / "actor/learner.pt", weights_only=True, mmap=True)
            ident = identities[arm] = validate_checkpoint_identity(
                state, cfg.actor_rollout_ref, expected_step=50
            )
            assert ident["arm"] == arm and state["backward_precision"] == "bf16"
            assert state["loss_mode"] == cfg.actor_rollout_ref.actor.policy_loss.loss_mode
            assert state["treatment_sha256"] == treatment_sha256(ident)
            if arm == "A06":
                assert state["loss_mode"] == "vanilla" and ident["clip_ratio_high"] == 1e10
        assert len({treatment_sha256(i) for i in identities.values()}) == 11

        class ModelConstruction(Exception):
            pass

        for arm, cfg in configs.items():
            worker = tiny_worker(cfg.actor_rollout_ref)
            worker.load_checkpoint(paths[arm] / "actor")
            torch.testing.assert_close(worker.model.weight, weights[arm], rtol=0, atol=0)
            assert worker.version == 50
            # Reject before touching the model, optimizer, or trainer version; evaluator before HF construction.
            worker.version = 123
            with (
                patch.object(
                    worker.model, "load_state_dict", side_effect=AssertionError("wrong model loaded")
                ),
                patch.object(
                    worker.optimizer, "load_state_dict", side_effect=AssertionError("wrong optimizer loaded")
                ),
                patch.object(benchmark, "hf_tokenizer", return_value=None),
                patch.object(
                    benchmark.AutoModelForCausalLM, "from_pretrained", side_effect=ModelConstruction
                ) as load,
            ):
                for other, path in paths.items():
                    if other == arm:
                        try:
                            benchmark.evaluate(cfg, path, Path(tmp), 32, 42)
                        except ModelConstruction:
                            pass
                        else:
                            raise AssertionError("Same-arm evaluator did not reach model initialization")
                        continue
                    raises_identity(lambda: worker.load_checkpoint(path / "actor"))
                    raises_identity(lambda: benchmark.evaluate(cfg, path, Path(tmp), 32, 42))
                    assert worker.version == 123
                assert load.call_count == 1
        cfg = configs["A05"].actor_rollout_ref
        state = torch.load(paths["A05"] / "actor/learner.pt", weights_only=True, mmap=True)
        for key in ("loss_mode", "backward_precision", "treatment_identity", "treatment_sha256"):
            missing = {k: v for k, v in state.items() if k != key}
            raises_identity(lambda: validate_checkpoint_identity(missing, cfg))
        for field, bad in (("loss_mode", "raw_pg"), ("backward_precision", "fp32")):
            raises_identity(lambda: validate_checkpoint_identity(dict(state, **{field: bad}), cfg))
        corrupt = dict(state["treatment_identity"], sft_weights_sha256="0" * 64)
        for sha in (treatment_sha256(corrupt), state["treatment_sha256"]):
            raises_identity(
                lambda: validate_checkpoint_identity(
                    dict(state, treatment_identity=corrupt, treatment_sha256=sha), cfg
                )
            )
        raises_identity(lambda: validate_checkpoint_identity(state, cfg, expected_step=49))
        for arm, cfg_full in configs.items():
            tagged = cfg_full.actor_rollout_ref
            # A wrong tag must fail independent canonical validation, even before comparing saved state.
            wrong_tag = OmegaConf.create(OmegaConf.to_container(tagged, resolve=True))
            wrong_tag.model.chess_ablation_arm = "A03" if arm != "A03" else "A05"
            raises_identity(lambda: checkpoint_identity(wrong_tag))
            legacy = {
                "version": 50,
                "lag": tagged.rollout.policy_lag,
                "precision": "nvfp4",
                "attention": AttentionOptions.from_config(tagged.model).record(),
            }
            raises_identity(lambda: validate_checkpoint_identity(legacy, tagged))
        for arm, field, value in (
            ("A03", "actor.policy_loss.loss_mode", "token_is"),
            ("A04", "actor.policy_loss.loss_mode", "tis2"),
            ("A05", "model.backward_precision", "fp32"),
            ("A06", "actor.clip_ratio_high", 0.2),
            ("A07", "rollout.collect_full_log_probs", False),
            ("A08", "model.attn_backend", "native"),
            ("A09", "model.attn_compute_dtype", "native"),
            ("A10", "actor.policy_loss.loss_mode", "vanilla"),
            ("A11", "ref.attn_backend", "math"),
            ("A12", "rollout.policy_lag", 0),
            ("A13", "model.attn_key_extent", 0),
        ):
            changed = OmegaConf.create(OmegaConf.to_container(configs[arm].actor_rollout_ref, resolve=True))
            OmegaConf.update(changed, field, value, force_add=True)
            raises_identity(lambda: checkpoint_identity(changed))
        # Each enabled math variant round-trips bounded and rejects pilot <-> bounded at both entry points.
        for arm in ("A08", "A09", "A10", "A11", "A13"):
            bounded = OmegaConf.create(OmegaConf.to_container(configs[arm], resolve=True))
            OmegaConf.update(bounded, "actor_rollout_ref.model.attn_decode_tiling", "bounded", force_add=True)
            model_cfg = bounded.actor_rollout_ref
            worker = tiny_worker(model_cfg)
            bounded_path = Path(tmp) / f"{arm}_bounded" / "global_step_50"
            worker.save_checkpoint(bounded_path / "actor", None, 50)
            worker.load_checkpoint(bounded_path / "actor")
            assert worker.treatment_identity["attn_decode_tiling"] == "bounded"
            assert worker.treatment_identity["ref_attn_decode_tiling"] == "pilot"
            assert worker.attention_options.record()["decode_tiling"] == "bounded"
            pilot_worker = tiny_worker(configs[arm].actor_rollout_ref)
            raises_identity(lambda: worker.load_checkpoint(paths[arm] / "actor"))
            raises_identity(lambda: pilot_worker.load_checkpoint(bounded_path / "actor"))
            with patch.object(benchmark.AutoModelForCausalLM, "from_pretrained", side_effect=AssertionError):
                raises_identity(lambda: benchmark.evaluate(bounded, paths[arm], Path(tmp), 32, 42))
                raises_identity(lambda: benchmark.evaluate(configs[arm], bounded_path, Path(tmp), 32, 42))
            OmegaConf.update(model_cfg, "ref.attn_decode_tiling", "bounded", force_add=True)
            raises_identity(lambda: checkpoint_identity(model_cfg))
        native = OmegaConf.create(OmegaConf.to_container(configs["A06"].actor_rollout_ref, resolve=True))
        with open_dict(native.model):
            native.model.pop("chess_ablation_arm")
        native.actor.clip_ratio_high = 0.2
        for cfg_part in (native.model, native.ref):
            with open_dict(cfg_part):
                cfg_part.pop("attn_decode_tiling", None)
        historical = {"version": 50, "lag": 0, "precision": "nvfp4"}
        untagged = validate_checkpoint_identity(historical, native, expected_step=50)
        assert untagged["attn_decode_tiling"] == untagged["ref_attn_decode_tiling"] == "pilot"
        schema1 = {
            k: v for k, v in untagged.items() if k not in ("attn_decode_tiling", "ref_attn_decode_tiling")
        }
        schema1["schema"] = 1
        saved = dict(
            historical,
            treatment_identity=schema1,
            treatment_sha256=treatment_sha256(schema1),
            **{
                k: untagged[k]
                for k in (
                    "rollout_precision",
                    "attention",
                    "ref_attention",
                    "loss_mode",
                    "backward_precision",
                )
            },
        )
        assert validate_checkpoint_identity(saved, native, expected_step=50) == untagged
        OmegaConf.update(native, "model.attn_decode_tiling", "bounded", force_add=True)
        raises_identity(lambda: validate_checkpoint_identity(saved, native))
    print(
        "PASS: eleven matching loads, 110 cross-arm worker and evaluator rejections, corrupted/legacy identity rules"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", type=Path, required=True)
    check(parser.parse_args().sft)
