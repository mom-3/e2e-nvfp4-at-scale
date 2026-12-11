"""CPU assertions for the exact training config, input, policy identities and terminal evaluator."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from unittest.mock import Mock, patch

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch

from llm_tokens.chess.attention_ablation import AttentionOptions
from llm_tokens.chess.rl_identity import checkpoint_identity, projection_options, treatment_sha256, validate_checkpoint_identity
from scripts.ablation_50m_m1m2.check_arm_matrix import verify_config, verify_sft
from scripts.tm50.arms import ARMS, lag, overrides


ROOT = Path(__file__).resolve().parents[2]


def verify_arm(arm, config, sft):
    verify_config(arm, config, sft)
    identity = checkpoint_identity(config.actor_rollout_ref)
    assert identity["arm"] == arm
    assert identity["attention"] == identity["ref_attention"]
    assert identity["loss_mode"] == "vanilla" and identity["lag"] == lag(arm)
    return identity


def check_terminal_command():
    startup = Path(__file__).with_name("startup.sh").read_text()
    statements = startup.replace(chr(92) + "\n", " ").splitlines()
    (command,) = [shlex.split(line) for line in statements
                  if line.lstrip().startswith("python ") and "eval_full_benchmark.py" in line]
    for key, value in (("--step", "600"), ("--batch-size", "32"), ("--seed", "42"),
                       ("--checkpoint", "$RUN_DIR/global_step_600")):
        assert command.count(key) == 1 and command[command.index(key) + 1] == value
    assert "--per-puzzle" in command and "--save-progress" in command


def compose_arm(arm, tmp, sft):
    # Read arguments from the real shell entry point without invoking the trainer.
    env = dict(os.environ, WORK=str(tmp), RUN_DIR=str(tmp / "run"), MODEL_DIR=str(sft),
               POLICY_LAG="0", PRECISION="nvfp4", PATH=str(tmp) + os.pathsep + os.environ["PATH"])
    argv = subprocess.check_output(["bash", str(ROOT / "scripts/pilot_50m/stage2.sh"), *overrides(arm)], env=env)
    prefix, entry, *flags, empty = argv.decode().split("\0")
    assert (prefix, entry, empty) == ("-m", "verl.trainer.main_ppo", "")
    cfg = compose(config_name="ppo_trainer", overrides=flags)
    OmegaConf.resolve(cfg)
    return cfg


def check_policy_loaders(config, checkpoint):
    from scripts.chess_grpo import eval_full_benchmark as benchmark
    from verl.workers import local_chess_workers as workers

    class ReachedProjectionSetup(Exception):
        pass

    actor = config.actor_rollout_ref
    flags = projection_options(actor.model)
    state = checkpoint_identity(actor)
    fixture = dict(state, model={}, version=600, treatment_identity=state, treatment_sha256=treatment_sha256(state))
    checkpoint.mkdir(parents=True)
    (checkpoint / "actor").mkdir()
    torch.save(fixture, checkpoint / "actor/learner.pt")
    with (
        patch.object(benchmark, "hf_tokenizer", return_value=None),
        patch.object(benchmark.AutoModelForCausalLM, "from_pretrained", return_value=Mock()),
        patch.object(benchmark, "assert_rotary_config"),
        patch.object(benchmark, "require_finite"),
        patch.object(benchmark, "prepare_training_model", side_effect=ReachedProjectionSetup) as prepare,
    ):
        try:
            benchmark.evaluate(config, checkpoint, checkpoint.parent, 32, 42)
        except ReachedProjectionSetup:
            assert prepare.call_args.kwargs == dict(backward_mode="bf16", **flags)
        else:
            raise AssertionError("Terminal evaluator skipped treatment install")

    worker = object.__new__(workers.LocalChessWorkerGroup)
    worker.config = actor
    worker.device = torch.device("cpu")
    worker.attention_options = worker.ref_attention_options = AttentionOptions()
    for reference in (False, True):
        with (
            patch.object(workers.AutoModelForCausalLM, "from_pretrained", return_value=Mock()),
            patch.object(workers, "assert_rotary_config"),
            patch.object(workers, "prepare_training_model", side_effect=ReachedProjectionSetup) as prepare,
        ):
            try:
                worker._model(reference=reference)
            except ReachedProjectionSetup:
                assert prepare.call_args.kwargs == dict(backward_mode="bf16", **({} if reference else flags))
            else:
                raise AssertionError("Worker skipped treatment install")
    return fixture


def check_all(sft):
    check_terminal_command()
    with (tempfile.TemporaryDirectory() as temp,
          initialize_config_dir(version_base=None, config_dir=str(ROOT / "rl/verl/trainer/config"))):
        tmp = Path(temp)
        (tmp / "repo").symlink_to(ROOT, target_is_directory=True)
        python = tmp / "python"
        python.write_text('#!/bin/bash\nprintf "%s\\0" "$@"\n')
        python.chmod(0o755)
        configs = {arm: compose_arm(arm, tmp, sft) for arm in ARMS}
        fixtures = {}
        for arm, config in configs.items():
            verify_arm(arm, config, sft)
            fixtures[arm] = check_policy_loaders(config, tmp / arm / "global_step_600")
        for arm, state in fixtures.items():
            for other, config in configs.items():
                try:
                    validate_checkpoint_identity(state, config.actor_rollout_ref, expected_step=600)
                except ValueError:
                    if arm == other:
                        raise
                else:
                    assert arm == other, "Accepted a different treatment's checkpoint"
    print("All resolved pilot recipes, fixed reference, terminal evaluation and cross-arm rejections passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if bool(args.arm) != bool(args.config):
        parser.error("--arm and --config must be used together")
    verify_sft(args.sft)
    if args.arm:
        verify_arm(args.arm, OmegaConf.load(args.config), args.sft)
        check_terminal_command()
        print(f"TM50_CPU_CONFIG_AND_CLEAN_SFT_OK {args.arm}")
    else:
        check_all(args.sft)
