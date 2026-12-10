"""Exercise pilot Hydra arms, lagged publication and final evaluator on CPU."""

import argparse
import os
import shlex
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from verl.trainer.ppo.chess_diagnostics import group_reward_metrics, signed_ratio_metrics
from verl import DataProto
from verl.workers.fsdp_workers import ActorRolloutRefWorker
from verl.workers.local_chess_workers import LocalChessWorkerGroup

from arms import ARMS, lag, overrides
from check_arm_matrix import PILOT_TOKENIZER_FILES, verify_config, verify_scoring, verify_sft

ROOT = Path(__file__).resolve().parents[2]


def composed_matrix(sft):
    with (
        tempfile.TemporaryDirectory() as working,
        initialize_config_dir(version_base=None, config_dir=str(ROOT / "rl/verl/trainer/config")),
    ):
        tmp = Path(working)
        (tmp / "repo").symlink_to(ROOT, target_is_directory=True)
        # Intercept the actual shell entry point's argv, then compose those exact Hydra flags.
        python = tmp / "python"
        python.write_text('#!/bin/bash\nprintf "%s\\0" "$@"\n')
        python.chmod(0o755)
        env = dict(
            os.environ,
            WORK=working,
            MODEL_DIR=str(sft),
            RUN_DIR=str(tmp / "run"),
            PRECISION="nvfp4",
            PATH=working + os.pathsep + os.environ["PATH"],
        )
        for arm in ARMS:
            command = ["bash", str(ROOT / "scripts/pilot_50m/stage2.sh"), *overrides(arm)]
            argv = (
                subprocess.check_output(command, env=dict(env, POLICY_LAG=str(lag(arm)))).decode().split("\0")
            )
            assert argv[:2] == ["-m", "verl.trainer.main_ppo"] and argv[-1] == ""
            cfg = compose(config_name="ppo_trainer", overrides=argv[2:-1])
            OmegaConf.resolve(cfg)
            verify_config(arm, cfg, sft)
            if arm == "A03":
                check_scorer_rejections(cfg, sft, tmp)
            yield arm, cfg


def check_scorer_rejections(cfg, sft, temporary):
    for path, value in (
        ("custom_reward_function.name", "other_scorer"),
        ("custom_reward_function.path", str(temporary / "other.py")),
        ("reward_model.reward_manager", "naive"),
        ("data.tokenizer", "different_tokenizer"),
    ):
        changed = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        OmegaConf.update(changed, path, value, force_add=True)
        try:
            verify_scoring(changed, sft)
        except ValueError:
            continue
        raise AssertionError(f"Accepted a changed scorer/tokenizer setting: {path}")
    modified = temporary / "changed_tokenizer"
    modified.mkdir()
    for name in PILOT_TOKENIZER_FILES:
        if name == "vocab.json":
            (modified / name).write_bytes((sft / name).read_bytes() + b" ")
        else:
            (modified / name).symlink_to(sft / name)
    try:
        verify_scoring(cfg, modified)
    except ValueError as err:
        assert "vocab.json" in str(err)
    else:
        raise AssertionError("Accepted modified clean tokenizer bytes")


def check_lag(lag_steps, snapshot_dir):
    # Drive the production selector, publisher, version guard, and validation RNG
    # with scalar models. The scalar stores the version actually loaded for sampling.
    worker = object.__new__(LocalChessWorkerGroup)
    worker.lag, worker.version = lag_steps, 0
    worker.snapshots, worker._loaded_behavior_version = {}, None
    worker.model = torch.nn.Linear(1, 1, bias=False)
    worker.model.weight.data.zero_()
    behavior = torch.nn.Linear(1, 1, bias=False) if lag_steps else worker.model
    generator = torch.Generator().manual_seed(42)
    worker.rollout = SimpleNamespace(module=behavior, generator=generator)
    worker.validation_rng = generator.get_state()
    worker.separate_behavior, worker.diagnostics = bool(lag_steps), True
    worker.snapshot_dir = snapshot_dir
    worker._previous_weights = worker._model_state()
    worker._probe_logits = lambda: worker.model.weight.detach().clone()
    worker._previous_logits = worker._probe_logits()
    worker._sync = lambda: None
    worker.scheduler = SimpleNamespace(step=lambda: None)

    def step(batch):
        worker.model.weight.data.add_(1)
        worker.actor.optimizer_updates += 1
        return {}

    worker.actor = SimpleNamespace(config=SimpleNamespace(ppo_mini_batch_size=128), update_policy=step)
    worker._publish()

    def sample(_, prompts):
        torch.rand(1, generator=generator)
        return DataProto.from_dict(tensors={"value": torch.full((128,), behavior.weight.item())})

    def draw(validate):
        return worker.generate_multi_turn_sequences(SimpleNamespace(meta_info={"validate": validate}))

    with patch.object(ActorRolloutRefWorker, "_generate_multi_turn_sequences", sample):
        for version in range(600):
            if version in (0, 1, 63, 64, 65, 599):
                rng = generator.get_state()
                validation = draw(True)
                assert torch.all(validation.batch["value"] == version)
                assert torch.equal(generator.get_state(), rng)
            batch = draw(False)
            age = min(lag_steps, version)
            assert np.all(batch.non_tensor_batch["behavior_version"] == version - age)
            assert torch.all(batch.batch["value"] == version - age)
            if version == 65:
                batch.non_tensor_batch["behavior_version"][7] += 1
                try:
                    worker.update_actor(batch)
                except RuntimeError as exc:
                    assert "Incorrect behavior versions" in str(exc)
                else:
                    raise AssertionError("accepted a mixed-version rollout")
                batch.non_tensor_batch["behavior_version"][7] -= 1
            metrics = worker.update_actor(batch).meta_info["metrics"]
            assert metrics["actor/policy_lag"] == [age]
            assert metrics["actor/learner_version"] == [version]
            assert metrics["actor/behavior_version"] == [version - age]
            if lag_steps:
                assert set(worker.snapshots) == set(range(max(0, version + 1 - lag_steps), version + 2))


def check_terminal_command():
    # Read the executable statement, with the shell continuations joined.
    startup = Path(__file__).with_name("startup.sh").read_text()
    statements = startup.replace(chr(92) + chr(10), " ").splitlines()
    (command,) = [
        shlex.split(line)
        for line in statements
        if line.lstrip().startswith("python ") and "scripts/chess_grpo/eval_full_benchmark.py" in line
    ]
    for name, value in (
        ("--batch-size", "32"),
        ("--seed", "42"),
        ("--step", "600"),
        ("--checkpoint", "$RUN_DIR/global_step_600"),
    ):
        assert command.count(name) == 1 and command[command.index(name) + 1] == value


def check_terminal_loader(cfg, sft):
    from llm_tokens.chess.rl_identity import checkpoint_identity, treatment_sha256
    from scripts.chess_grpo import eval_full_benchmark as benchmark

    class StopAfterLoad(Exception):
        pass

    treatment = checkpoint_identity(cfg.actor_rollout_ref)
    fields = ("precision", "rollout_precision", "lag", "attention", "ref_attention", "loss_mode", "backward_precision")
    metadata = {key: treatment[key] for key in fields}
    metadata.update(version=600, treatment_identity=treatment, treatment_sha256=treatment_sha256(treatment))
    with (
        patch.object(benchmark.torch, "load", return_value=metadata),
        patch.object(benchmark, "hf_tokenizer", return_value=None),
        patch.object(benchmark.AutoModelForCausalLM, "from_pretrained", side_effect=StopAfterLoad) as load,
    ):
        try:
            benchmark.evaluate(cfg, Path("/unused/global_step_600"), Path("/unused"), 32, 42)
        except StopAfterLoad:
            load.assert_called_once_with(str(sft), torch_dtype=torch.float32, attn_implementation="sdpa")
        else:
            raise AssertionError("Final evaluator unexpectedly skipped model construction")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    signs = torch.tensor([1, -1, -1, 0])
    logs = torch.tensor([2.9, 0.5, 4, 8]).log()
    metrics = signed_ratio_metrics(logs, signs, 0.2, 0.2, 3)
    assert metrics["rollout_corr/positive_ppo_gate_fraction"] == 1
    assert (
        metrics["rollout_corr/negative_tis2_cap_fraction"]
        == metrics["rollout_corr/negative_dual_gate_fraction"]
        == 0.5
    )
    stats = group_reward_metrics(torch.tensor([0, 0, 1, 0]), ["a", "b", "a", "b"])
    assert (
        stats["rollout_corr/group_reward_variance"] == 0.25
        and stats["rollout_corr/flat_reward_group_fraction"] == 0.5
    )
    verify_sft(args.sft)
    check_terminal_command()
    for arm, config in composed_matrix(args.sft):
        check_terminal_loader(config, args.sft)
        print(f"{arm}: pilot config and terminal FP32 loader passed")
    for age in (0, 64):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            check_lag(age, path)
            steps = {1, 49, 50, 199, 200, 599, 600}
            assert {f.name for f in path.iterdir()} == {f"step_{s}.pt" for s in steps}
            for step in steps:
                saved = torch.load(path / f"step_{step}.pt", weights_only=True)
                assert saved["version"] == saved["model"]["weight"].item() == step
    print("LAG_CPU_OK 600 fresh + 600 lag64 updates including warmup, validation and version rejection")
