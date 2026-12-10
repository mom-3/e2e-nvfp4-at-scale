"""Compare the score-free validation path against the exact score-retaining pilot implementation on CPU.

Run in a Git checkout, or supply --reference-root with an extracted 972b2e4 tree. --sft loads real clean
50M parameters; the default small model exercises the same projection wrappers and attention backend.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from transformers import AutoModelForCausalLM, LogitsProcessorList, Qwen3Config, Qwen3ForCausalLM

from llm_tokens.chess.projection_precision import prepare_training_model
from verl import DataProto
from verl.reward_function_multiturn import compute_score_batch
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers import fsdp_workers
from verl.workers.local_chess_workers import LocalChessWorkerGroup, LocalRolloutContext
from verl.workers.rollout import hf_rollout


ROOT = Path(__file__).resolve().parents[2]
PILOT = "972b2e4"


def reference_module(current, root):
    rel = Path(current.__file__).resolve().relative_to(ROOT)
    source = (
        (root / rel).read_bytes()
        if root
        else subprocess.check_output(["git", "show", f"{PILOT}:{rel}"], cwd=ROOT)
    )
    name = current.__package__ + "._retained_scores_test_" + current.__name__.split(".")[-1]
    module = ModuleType(name)
    module.__package__, module.__file__ = current.__package__, str(rel)
    sys.modules[name] = module
    exec(compile(source, str(rel), "exec"), module.__dict__)
    return module


def tensor_hash(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def run(condition, sft, controller, rollout_module, retained, repeats):
    torch.manual_seed(1729)
    if sft:
        model = AutoModelForCausalLM.from_pretrained(
            sft, torch_dtype=torch.float32, attn_implementation="sdpa"
        )
    else:
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=85,
                hidden_size=48,
                head_dim=16,
                intermediate_size=96,
                num_hidden_layers=2,
                num_key_value_heads=1,
                num_attention_heads=3,
                use_sliding_window=False,
                bos_token_id=0,
                eos_token_id=1,
                pad_token_id=0,
            )
        )
    prepare_training_model(model, condition, "adamw", backward_mode="bf16")
    cfg = OmegaConf.create(
        dict(
            n=1,
            seed=42,
            max_model_len=64,
            response_length=8,
            temperature=1.0,
            val_kwargs={"temperature": 1.0},
            calculate_log_probs=True,
            collect_full_log_probs=True,
            multi_turn={"max_env_calls": 3},
        )
    )
    sampler = rollout_module.CUDATurnRollout(model, cfg)
    ctx = [[8, 58, 59, 8, 39, 37, 6, 49, 58], [8, 63, 62, 8, 34, 36, 6, 56, 63, 8, 26, 28]]

    class Tokenizer:
        bos_token_id = 0
        env_token = "<call_env>"
        _convert_token_to_id = staticmethod(lambda _: 84)

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[[70]] * len(text) if isinstance(text, list) else [70])

    tokenizer = Tokenizer()
    worker = SimpleNamespace(
        config=SimpleNamespace(rollout=cfg),
        _is_rollout=True,
        separate_behavior=False,
        version=0,
        lag=0,
        tokenizer=tokenizer,
        generation_config=model.generation_config,
        rollout_sharding_manager=LocalRolloutContext(),
        rollout=sampler,
        validation_rng=torch.Generator().manual_seed(7).get_state(),
    )
    emit = controller.ActorRolloutRefWorker._generate_multi_turn_sequences

    def draw(validate, environment=False):
        prompts = fsdp_workers._build_dataproto(ctx, pad_id=0, eos_id=1, device="cpu")
        if environment:
            replies = np.empty(2, dtype=object)
            replies[:] = [["reply"], []]
            prompts.non_tensor_batch["env_replies"] = replies
        prompts.meta_info.update(validate=validate, do_sample=True)
        return LocalChessWorkerGroup.generate_multi_turn_sequences(worker, prompts).batch

    original_gen = model.generate
    history = []

    def traced_generate(*args, **kwargs):
        generated = original_gen(*args, **kwargs)
        history.append(sum(score.numel() * score.element_size() for score in (generated.scores or ())))
        return generated

    snapshots = {}
    elapsed = []
    validation_bytes = 0
    # Directly drive the production version/RNG switch and all multi-turn stitching.
    with (
        patch.object(fsdp_workers.ActorRolloutRefWorker, "_generate_multi_turn_sequences", emit),
        patch.object(model, "generate", traced_generate),
    ):
        train_rng = sampler.generator.get_state()
        for rep in range(repeats + 1):
            worker.validation_rng = torch.Generator().manual_seed(7 + rep).get_state()
            started = time.perf_counter()
            val = draw(True)
            wall_time = time.perf_counter() - started
            if rep:
                elapsed.append(wall_time)
            assert torch.equal(train_rng, sampler.generator.get_state())
            assert ("rollout_log_probs" in val) == retained
            assert "rollout_vocab_log_probs" not in val
            snapshots[f"validation_{rep}"] = {
                key: tensor_hash(val[key]) for key in val.keys() if key != "rollout_log_probs"
            }
            snapshots[f"validation_rng_{rep}"] = tensor_hash(worker.validation_rng)
            validation_bytes += sum(history)
            assert (sum(history) > 0) == retained
            history.clear()
        # Force two different legal chess lines via HF's logits processor; run real model forwards,
        # categorical draws, environment stitching and EOS logic for both rounds.
        token_to_move = {20: "Pe2e4", 21: "Pg2g3", 22: "Ng1f3", 84: "<call_env>", 70: "Pe7e5", 0: ""}

        class ForceMoves:
            def __call__(self, input_ids, scores):
                rules = {ctx[0][-1]: 20, ctx[1][-1]: 21, 70: 22, 20: 84, 21: 84, 22: 84}
                actions = torch.tensor([rules[int(row[-1])] for row in input_ids], device=scores.device)
                return torch.full_like(scores, -torch.inf).scatter_(-1, actions[:, None], 0)

        def force_generate(*args, **kwargs):
            return traced_generate(*args, logits_processor=LogitsProcessorList([ForceMoves()]), **kwargs)

        with patch.object(model, "generate", force_generate):
            forced_val = draw(True, environment=True)
        responses = forced_val["responses"].tolist()
        assert responses == [[20, 84, 70, 22, 84], [21, 84, 0, 0, 0]], responses
        assert forced_val["response_mask"].tolist() == [[1, 1, 0, 1, 1], [1, 1, 0, 0, 0]]
        strings = [" ".join(token_to_move[t] for t in row) for row in responses]
        rewards = compute_score_batch(["chess"] * 2, strings, [["e2e4", "g1f3"], ["e2e4"]], [{}] * 2)
        snapshots["rewards"] = [int(x["score"]) for x in rewards]
        assert snapshots["rewards"] == [1, 0] and len(history) == 2
        snapshots["two_turn_validation_rng"] = tensor_hash(worker.validation_rng)
        assert torch.equal(train_rng, sampler.generator.get_state())
        history.clear()
        train = draw(False)
        snapshots["next_training_batch"] = {key: tensor_hash(train[key]) for key in train.keys()}
        snapshots["next_training_rng"] = tensor_hash(sampler.generator.get_state())
        assert "rollout_vocab_log_probs" in train and sum(history) > 0

        if not sft:
            # Alternate decode and chunk concatenation share this flag. Verify both explicitly on the fast fixture.
            for layout, interval in (("chunks", 0), ("compacted", 2)):
                sampler.decode_micro_batch_size = 1
                sampler.compact_interval = interval
                extra = draw(True)
                assert ("rollout_log_probs" in extra) == retained
                snapshots[layout] = {
                    key: tensor_hash(extra[key]) for key in extra.keys() if key != "rollout_log_probs"
                }
                snapshots[f"{layout}_rng"] = tensor_hash(worker.validation_rng)
                assert tensor_hash(sampler.generator.get_state()) == snapshots["next_training_rng"]

    # Execute a production TIS + exact-SC update from that training draw and its actual full behavior log-probs.
    actor_cfg = OmegaConf.create(
        dict(
            ulysses_sequence_parallel_size=1,
            entropy_from_logits_with_chunking=False,
            use_torch_compile=False,
            clip_ratio=0.2,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            clip_ratio_c=3.0,
            entropy_coeff=0,
            loss_agg_mode="token-mean",
            use_kl_loss=True,
            kl_loss_type="low_var_kl",
            kl_loss_coef=0.001,
            policy_loss={"loss_mode": "tis2_sc"},
            ppo_mini_batch_size=2,
            ppo_micro_batch_size_per_gpu=2,
            ppo_epochs=1,
            use_dynamic_bsz=False,
            grad_clip=1.0,
        )
    )
    optim = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=(0.9, 0.95), foreach=False)
    actor = DataParallelPPOActor(actor_cfg, model, optim, explicit_precision=True)
    snapshots["grads"] = {}

    def record(name):
        def hook(grad):
            snapshots["grads"][name] = tensor_hash(grad)

        return hook

    handles = [p.register_hook(record(name)) for name, p in model.named_parameters()]
    batch = DataProto.from_dict(
        tensors={
            **dict(train.items()),
            "old_log_probs": train["rollout_log_probs"],
            "advantages": torch.tensor([[1.0], [-1.0]]).expand_as(train["rollout_log_probs"]),
            "ref_log_prob": train["rollout_log_probs"].clone(),
        },
        meta_info={"temperature": cfg.temperature},
    )
    snapshots["actor_metrics"] = actor.update_policy(batch)
    assert actor.optimizer_updates == 1 and snapshots["actor_metrics"]["actor/grad_norm"][0] > 0
    for handle in handles:
        handle.remove()
    snapshots["parameters"] = [tensor_hash(p) for p in model.parameters()]
    snapshots["adamw"] = [{k: tensor_hash(t) for k, t in state.items()} for state in optim.state.values()]
    return snapshots, elapsed, validation_bytes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    old_controller, old_rollout = (
        reference_module(m, args.reference_root) for m in (fsdp_workers, hf_rollout)
    )
    for number, mode in enumerate(("nvfp4", "nvfp4_w4a16", "bf16")):
        runs = {}
        # Alternate A/B order by precision. Exclude one warmup draw per implementation.
        for retained in (True, False) if number % 2 == 0 else (False, True):
            modules = (old_controller, old_rollout) if retained else (fsdp_workers, hf_rollout)
            runs[retained] = run(mode, args.sft, *modules, retained, args.repeats)
        old, new = runs[True], runs[False]
        assert old[0] == new[0], [key for key in old[0] if old[0][key] != new[0][key]]
        print(
            json.dumps(
                dict(
                    mode=mode,
                    median_retained_s=statistics.median(old[1]),
                    median_score_free_s=statistics.median(new[1]),
                    all_retained_s=old[1],
                    all_score_free_s=new[1],
                    HF_score_bytes_reference=old[2],
                    HF_score_bytes_new=new[2],
                    model="clean50m" if args.sft else "tiny",
                    parity="exact",
                )
            ),
            flush=True,
        )
