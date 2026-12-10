"""CPU assertions for the deployed score losses, HF behavior scores and chess turn alignment."""

from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from transformers import Qwen3Config, Qwen3ForCausalLM

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_policy_loss, get_policy_loss_fn, tis2_centered_score
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.fsdp_workers import ActorRolloutRefWorker, _build_dataproto
from verl.workers.local_chess_workers import LocalRolloutContext
from verl.workers.rollout.hf_rollout import CUDATurnRollout


def score_loss(mode, lp, old, adv, mask, center=None):
    cfg = OmegaConf.create({"policy_loss": {"loss_mode": mode}})
    return get_policy_loss_fn(mode)(old, lp, adv, mask, "token-mean", cfg, score_center=center)[0]


def check_losses():
    ratios = torch.tensor([[0.7, 1.0, 1.3, 2.0, 4.0, 1.0]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    adv = torch.tensor([[2, -1, 3, -5, 4, 8.0]], requires_grad=True)
    lp = torch.full_like(ratios, -1.0, requires_grad=True)
    old = (lp.detach() - ratios.log()).requires_grad_()
    for mode, weights in (
        ("raw_pg", torch.ones_like(ratios)),
        ("token_is", ratios),
        ("tis2", ratios.clamp_max(2)),
    ):
        loss = score_loss(mode, lp, old, adv, mask)
        grad, grad_old, grad_adv = torch.autograd.grad(loss, (lp, old, adv), allow_unused=True)
        torch.testing.assert_close(grad, -adv.detach() * weights * mask / mask.sum())
        assert grad_old is None and grad_adv is None
    extreme_lp = torch.tensor([[-0.1]], requires_grad=True)
    extreme_old = torch.tensor([[-1000.0]])
    try:
        score_loss(
            "token_is", extreme_lp, extreme_old, torch.ones_like(extreme_lp), torch.ones_like(extreme_lp)
        )
    except FloatingPointError as exc:
        assert "exceeds float32" in str(exc)
    else:
        raise AssertionError("Unbounded token IS silently accepted an unrepresentable weight")
    cap_loss = score_loss(
        "tis2", extreme_lp, extreme_old, torch.ones_like(extreme_lp), torch.ones_like(extreme_lp)
    )
    torch.testing.assert_close(torch.autograd.grad(cap_loss, extreme_lp)[0], torch.full_like(extreme_lp, -2))
    # Vanilla dual clipping retains its lower negative gate and upper negative dual cap.
    delta = torch.tensor([[0.75, 0.95, 1.5, 2.5, 3.2, 1e8]]).log()
    for sign in (1.0, -1.0):
        lp = torch.full_like(delta, -3.0, requires_grad=True)
        old = lp.detach() - delta
        args = dict(
            old_log_prob=old,
            log_prob=lp,
            advantages=torch.full_like(lp, sign),
            response_mask=torch.ones_like(lp),
            cliprange=0.2,
            cliprange_low=0.2,
            clip_ratio_c=3.0,
        )
        for upper in (0.2, 1e10):
            loss = compute_policy_loss(**args, cliprange_high=upper)[0]
            r = delta.exp()
            gate = r <= 1 + upper if sign > 0 else ((r >= 0.8) & (r <= 3))
            torch.testing.assert_close(torch.autograd.grad(loss, lp)[0], -sign * r * gate / lp.numel())
    assert 1e10 > torch.exp(torch.tensor(20.0)).item()


def check_exact_center():
    logits = torch.randn(2, 4, 85, requires_grad=True)
    log_p = logits.log_softmax(-1)
    actions = torch.randint(0, 85, (2, 4, 1))
    p = log_p.detach().exp()
    log_q = torch.randn_like(logits).log_softmax(-1).requires_grad_()
    # At p=q the expectation of the categorical score is zero.
    null = tis2_centered_score(log_p, log_p.detach()).sum()
    assert torch.autograd.grad(null, logits, retain_graph=True)[0].abs().max() < 1e-7
    mask = torch.ones(2, 4, dtype=torch.bool)
    mask[0, 2] = False
    log_q_padded = log_q.masked_fill(~mask.unsqueeze(-1), -torch.inf)
    center = tis2_centered_score(log_p, log_q_padded)
    old = log_q.detach().gather(-1, actions).squeeze(-1).masked_fill(~mask, 0.0)
    chosen = log_p.gather(-1, actions).squeeze(-1)
    adv = torch.randn(2, 4)
    loss = score_loss("tis2_sc", chosen, old, adv, mask, center=center)
    g, gq = torch.autograd.grad(loss, (logits, log_q), allow_unused=True)
    assert gq is None
    mass = torch.minimum(p, 2 * log_q.detach().exp())
    chosen_weight = (chosen.detach() - old).exp().clamp_max(2)
    onehot = torch.zeros_like(p).scatter_(-1, actions, 1.0)
    analytic = chosen_weight[..., None] * (onehot - p) - (mass - p * mass.sum(-1, keepdim=True))
    torch.testing.assert_close(g, -analytic * (adv * mask / mask.sum())[..., None])


def check_actor_sampler():
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=85,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            bos_token_id=0,
            pad_token_id=0,
            eos_token_id=1,
        )
    ).eval()
    prompts = _build_dataproto([[8, 13], [12, 13, 14]], pad_id=0, eos_id=1, device="cpu")
    rollout = OmegaConf.create(
        dict(temperature=0.73, seed=42, max_model_len=48, val_kwargs={"temperature": 1.0})
    )
    sampler = CUDATurnRollout(model, rollout)
    kwargs = dict(stop_token_ids=[84], n=1, max_tokens=6)
    state = sampler.generator.get_state()
    vanilla = sampler.generate_sequences(prompts, **kwargs)
    final_rng = sampler.generator.get_state()
    sampler.generator.set_state(state)
    rollout.collect_full_log_probs = True
    full = sampler.generate_sequences(prompts, **kwargs)
    for key in vanilla.batch.keys():
        assert torch.equal(full.batch[key], vanilla.batch[key])
    assert torch.equal(sampler.generator.get_state(), final_rng)
    vocab = full.batch["rollout_vocab_log_probs"]
    torch.testing.assert_close(vocab.exp().sum(-1), torch.ones_like(vocab[..., 0]))
    actions = full.batch["responses"]
    assert torch.equal(vocab.gather(-1, actions[..., None]).squeeze(-1), full.batch["rollout_log_probs"])
    # HF's scores are post-temperature. Verify independently at the actual prefilling positions.
    inputs = prompts.batch
    logits = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        position_ids=(inputs["attention_mask"].cumsum(1) - 1).masked_fill(inputs["attention_mask"] == 0, 1),
    ).logits
    torch.testing.assert_close(
        vocab[:, 0], (logits[:, -1] / rollout.temperature).log_softmax(-1), atol=2e-6, rtol=1e-6
    )
    # Run the production actor's private forward + reduction with the same scored trajectories.
    cfg = OmegaConf.create(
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
    actor = DataParallelPPOActor(
        cfg, model, torch.optim.AdamW(model.parameters(), lr=1e-5), explicit_precision=True
    )
    mask = torch.arange(actions.shape[1]) < full.batch["response_lengths"][:, None]
    ids = torch.cat([inputs["input_ids"], actions], dim=1)
    attn = torch.cat([inputs["attention_mask"], mask], dim=1)
    packed = {
        "input_ids": ids,
        "responses": actions,
        "attention_mask": attn,
        "position_ids": (attn.cumsum(1) - 1).clamp_min(0),
        "rollout_vocab_log_probs": vocab,
    }
    entropy, lp, _, center = actor._forward_micro_batch(packed, temperature=rollout.temperature)
    ones = torch.ones_like(lp)
    loss, metrics = actor._policy_loss(
        lp, full.batch["rollout_log_probs"], ones, mask, entropy, lp.detach(), center
    )
    loss.backward()
    assert metrics["actor/kl_loss"] == 0.0 and model.lm_head.weight.grad.isfinite().all()
    batch = DataProto.from_dict(
        tensors={
            **packed,
            "advantages": ones,
            "response_mask": mask,
            "old_log_probs": full.batch["rollout_log_probs"],
            "ref_log_prob": lp.detach(),
        },
        meta_info={"temperature": rollout.temperature},
    )
    metrics = actor.update_policy(batch)
    assert actor.optimizer_updates == 1 and metrics["actor/grad_norm"][0] > 0

    # The alternate compact/manual path returns the same chosen/full values on valid actions.
    rollout.compact_interval = 2
    manual = CUDATurnRollout(model, rollout).generate_sequences(prompts, **kwargs)
    valid = torch.arange(manual.batch["responses"].size(1)) < manual.batch["response_lengths"][:, None]
    distribution = manual.batch["rollout_vocab_log_probs"][valid]
    chosen = distribution.gather(-1, manual.batch["responses"][valid][:, None]).squeeze(-1)
    assert torch.equal(chosen, manual.batch["rollout_log_probs"][valid])
    torch.testing.assert_close(distribution.exp().sum(-1), torch.ones_like(chosen))


def check_multiturn():
    # Scripted segments force a call-env, an observation, a stopped suffix and per-row budget truncation.
    class Segments:
        def generate_sequences(self, prompts, **kwargs):
            rows = []
            for ctx in prompts.non_tensor_batch["raw_prompt_ids"]:
                if ctx[-1] == 22:
                    rows.append([4, 84, 8, 9])
                elif ctx[-1] == 71:
                    rows.append([5, 6, 8, 1])
                else:
                    rows.append([7, 1])
            tokens = torch.zeros(len(rows), 4, dtype=torch.long)
            for j, row in enumerate(rows):
                tokens[j, : len(row)] = torch.tensor(row)
            vocab = torch.randn(len(rows), 4, 85).log_softmax(-1)
            return DataProto(
                batch=TensorDict(
                    {
                        "responses": tokens,
                        "response_lengths": torch.tensor(list(map(len, rows))),
                        "rollout_log_probs": vocab.gather(-1, tokens[..., None]).squeeze(-1),
                        "rollout_vocab_log_probs": vocab,
                    },
                    batch_size=[len(rows)],
                )
            )

    class Tokenizer:
        env_token = "<env>"

        def _convert_token_to_id(self, text):
            return 84

        def __call__(self, text, add_special_tokens=False):
            return SimpleNamespace(input_ids=[[70, 71]] * len(text) if isinstance(text, list) else [70, 71])

    import numpy as np

    prompts = _build_dataproto([[11], [22]], pad_id=0, eos_id=1, device="cpu")
    replies = np.empty(2, dtype=object)
    replies[:] = [[], ["reply"]]
    prompts.non_tensor_batch["env_replies"] = replies
    worker = SimpleNamespace(
        _is_rollout=True,
        generation_config=SimpleNamespace(pad_token_id=0, eos_token_id=1),
        tokenizer=Tokenizer(),
        rollout_sharding_manager=LocalRolloutContext(),
        rollout=Segments(),
        config=OmegaConf.create(
            {
                "rollout": {
                    "n": 1,
                    "response_length": 4,
                    "max_model_len": 48,
                    "calculate_log_probs": True,
                    "collect_full_log_probs": True,
                    "multi_turn": {"max_env_calls": 3},
                }
            }
        ),
    )
    batch = ActorRolloutRefWorker._generate_multi_turn_sequences(worker, prompts).batch
    assert batch["responses"].tolist() == [[7, 1, 0, 0, 0, 0], [4, 84, 70, 71, 5, 6]]
    keep = batch["response_mask"].bool()
    assert keep.tolist() == [[1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 1, 1]]
    all_logs = batch["rollout_vocab_log_probs"]
    assert torch.isneginf(all_logs[~keep]).all()
    chosen = all_logs.gather(-1, batch["responses"].unsqueeze(-1)).squeeze(-1)
    assert torch.equal(chosen[keep], batch["rollout_log_probs"][keep])
    torch.testing.assert_close(all_logs[keep].exp().sum(-1), torch.ones_like(chosen[keep]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    check_losses()
    check_exact_center()
    check_actor_sampler()
    check_multiturn()
    print(
        "PASS: score rules, dual-clip gates, exact-SC gradients, HF temperature/RNG, actor and multi-turn stitching"
    )
