"""Single-device learner and versioned behavior policies for chess GRPO."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, get_scheduler

from llm_tokens.chess.attention_ablation import AttentionOptions, install_attention
from llm_tokens.chess.numerics import require_finite
from llm_tokens.chess.projection_precision import prepare_training_model
from llm_tokens.chess.rl_identity import checkpoint_identity, projection_options, treatment_sha256, validate_checkpoint_identity
from llm_tokens.chess.rope import assert_rotary_config
from llm_tokens.chess.xla_ops import restore_tied_embeddings
from verl import DataProto
from verl.trainer.ppo.chess_diagnostics import relative_l2
from verl.trainer.ppo.chess_lag_probe import PairedLagProbe
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.fsdp_workers import ActorRolloutRefWorker


class LocalRolloutContext(nullcontext):
    timing = {}

    @staticmethod
    def preprocess_data(data):
        return data

    postprocess_data = preprocess_data


def rollout_forward_precision(config):
    return config.rollout.get("forward_precision") or config.model.forward_precision


class LocalChessWorkerGroup:
    """Run fixed policy lag using the original chess turn loop and GRPO actor."""

    lag_probe = None
    checkpoint_name = "learner.pt"
    attention_backend = "sdpa"

    world_size = 1
    _is_rollout = True
    rollout_sharding_manager = LocalRolloutContext()

    def __init__(self, config, tokenizer, *, device, device_count=1, mesh=None):
        self.device = device
        self.config = config
        self.treatment_identity = checkpoint_identity(config)
        self.tokenizer = tokenizer
        self.lag = int(config.rollout.get("policy_lag", 0))
        self.rollout_precision = rollout_forward_precision(config)
        self.attention_options = AttentionOptions.from_config(config.model)
        self.ref_attention_options = AttentionOptions.from_config(config.ref)
        self.separate_behavior = bool(self.lag or self.rollout_precision != config.model.forward_precision)
        self.version = 0
        self._loaded_behavior_version = None
        self.snapshots = {}
        actor_cfg = OmegaConf.create(OmegaConf.to_container(config.actor, resolve=True))
        actor_cfg.ppo_mini_batch_size *= config.rollout.n
        self.micro_batch = actor_cfg.ppo_micro_batch_size_per_gpu
        if self.micro_batch % device_count or actor_cfg.ppo_mini_batch_size % self.micro_batch:
            raise ValueError("XLA actor microbatch must be divisible by the mesh and divide the minibatch")
        self.model = self._model(check_checkpoint=True)
        self.generation_config = self.model.generation_config
        optim = config.actor.optim
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=optim.lr, betas=tuple(optim.get("betas", (0.9, 0.95))),
            weight_decay=optim.weight_decay, capturable=True, foreach=False, fused=False,
        )
        self.scheduler = get_scheduler(
            "constant_with_warmup" if optim.warmup_style == "constant" else "cosine",
            self.optimizer, num_warmup_steps=max(0, int(optim.lr_warmup_steps)),
            num_training_steps=int(optim.total_training_steps),
        )
        self.actor = DataParallelPPOActor(actor_cfg, self.model, self.optimizer, xla_mesh=mesh, explicit_precision=True)
        ref_model = self._model(reference=True).requires_grad_(False) if actor_cfg.use_kl_loss else None
        self.reference = DataParallelPPOActor(actor_cfg, ref_model, xla_mesh=mesh, explicit_precision=True) if ref_model else None
        behavior = self._model(precision=self.rollout_precision).requires_grad_(False) if self.separate_behavior else self.model
        self.rollout = self._rollout(behavior, config.rollout, mesh)
        self.validation_rng = self.rollout.generator.get_state()
        self.diagnostics = bool(actor_cfg.get("chess_diagnostics", False))
        self.snapshot_dir = actor_cfg.get("chess_snapshot_dir")
        if self.snapshot_dir and not self.diagnostics:
            raise ValueError("Paired master snapshots require chess diagnostics")
        self._publish()
        if self.diagnostics:
            tokens = tokenizer.encode("1. e4 e5 2. Nf3 Nc6 3. Bb5 a6", add_special_tokens=True)
            self._probe_tokens = torch.tensor([tokens], dtype=torch.long, device=self.device)
            self._previous_weights = self.snapshots.get(0) if self.lag else self._model_state()
            self._previous_logits = self._probe_logits()

        probe_path = actor_cfg.get("chess_lag_probe")
        if probe_path:
            self.lag_probe = PairedLagProbe(probe_path, self.device)
            self.lag_probe.record(self.model, self.version)

    def _model(self, *, check_checkpoint=False, precision=None, reference=False):
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model.path, torch_dtype=torch.float32, attn_implementation=self.attention_backend,
        )
        if check_checkpoint:
            require_finite(model.named_parameters(), step=0, phase="grpo_checkpoint")
        if self.config.model.get("rope_theta") is not None:
            assert_rotary_config(model, self.config.model.rope_theta)
        precision = precision or self.config.model.forward_precision
        backward_precision = self.config.model.get("backward_precision", "fp32")
        # All treatment arms use the same frozen A00 reference for the KL penalty.
        options = {} if reference else projection_options(self.config.model)
        prepare_training_model(model, precision, "adamw", backward_mode=backward_precision, **options)
        attention = self.ref_attention_options if reference else self.attention_options
        install_attention(model, attention)
        assert model._projection_backward_precision == backward_precision
        print(f"[GRPO] forward_precision={precision} backward_precision={backward_precision} attention={attention} reference={reference} projection_options={options}", flush=True)
        model = model.to(self.device)
        restore_tied_embeddings(model)
        return model

    def _model_state(self):
        return {name: tensor.detach().cpu().clone() for name, tensor in self.model.state_dict().items()}

    def _publish(self, state=None):
        if self.lag:
            self.snapshots[self.version] = self._model_state() if state is None else state
            self.snapshots.pop(self.version - self.lag - 1, None)

    @torch.no_grad()
    def _probe_logits(self):
        training = self.model.training
        self.model.eval()
        try:
            return self.model(input_ids=self._probe_tokens, use_cache=False).logits.float().cpu()
        finally:
            self.model.train(training)

    def generate_multi_turn_sequences(self, prompts):
        validate = prompts.meta_info.get("validate", False)
        version = self.version if validate else max(0, self.version - self.lag)
        if self.separate_behavior and self._loaded_behavior_version != version:
            state = self.model.state_dict() if validate or not self.lag else self.snapshots[version]
            self._loaded_behavior_version = None  # A failed load can copy some parameters.
            self.rollout.module.load_state_dict(state)
            self._loaded_behavior_version = version
        if validate:
            generator = self.rollout.generator
            training_rng = generator.get_state()
            try:
                generator.set_state(self.validation_rng)
                output = ActorRolloutRefWorker._generate_multi_turn_sequences(self, prompts)
                self.validation_rng = generator.get_state()
            finally:
                generator.set_state(training_rng)
        else:
            output = ActorRolloutRefWorker._generate_multi_turn_sequences(self, prompts)
        output.non_tensor_batch["behavior_version"] = np.full(len(output), version, dtype=np.int64)
        return output

    def _log_prob(self, data, actor, *, reference):
        micro_batch = self.micro_batch
        if self.device.type == "cuda":
            config = self.config.ref if reference else self.config.rollout
            micro_batch = config.get("log_prob_micro_batch_size_per_gpu") or micro_batch
        data.meta_info.update(
            micro_batch_size=micro_batch, use_dynamic_bsz=False, temperature=self.config.rollout.temperature,
        )
        log_prob, entropy, _ = actor.compute_log_prob(data, calculate_entropy=not reference)
        key = "ref_log_prob" if reference else "old_log_probs"
        result = {key: log_prob.detach().cpu()}
        if entropy is not None:
            result["entropys"] = entropy.detach().cpu()
        return DataProto.from_dict(tensors=result, meta_info={"temperature": self.config.rollout.temperature})

    def compute_ref_log_prob(self, data):
        return self._log_prob(data, self.reference, reference=True)

    def compute_log_prob(self, data):
        return self._log_prob(data, self.actor, reference=False)

    def update_actor(self, data):
        versions = data.non_tensor_batch["behavior_version"]
        # A new learner has no negative-version history. Check every sampled
        # row against the available policy age before changing the weights.
        if not len(versions) or not np.all(self.version - versions == min(self.version, self.lag)):
            raise RuntimeError(f"Incorrect behavior versions for learner {self.version}, lag {self.lag}")
        behavior_version = int(versions[0])
        if len(data) != self.actor.config.ppo_mini_batch_size:
            raise ValueError("Lag requires one optimizer minibatch per rollout")
        self.actor.optimizer_updates = 0
        metrics = self.actor.update_policy(data)
        if self.actor.optimizer_updates != 1:
            raise RuntimeError("Lag requires one successful optimizer update per rollout")
        self.scheduler.step()
        self._sync()
        self.version += 1
        state = self._model_state() if self.diagnostics else None
        self._publish(state)
        if self.diagnostics:
            logits = self._probe_logits()
            parameters = (name for name, _ in self.model.named_parameters())
            metrics["actor/weight_drift_rel_l2"] = [
                relative_l2((self._previous_weights[name], state[name]) for name in parameters)
            ]
            metrics["actor/logit_drift_rel_l2"] = [relative_l2([(self._previous_logits, logits)])]
            self._previous_weights, self._previous_logits = state, logits
            if self.snapshot_dir and self.version in (1, 49, 50, 199, 200, 599, 600):
                # Reuse the exact CPU master state already sampled for weight drift.
                path = Path(self.snapshot_dir) / f"step_{self.version}.pt"
                path.parent.mkdir(exist_ok=True, parents=True)
                staged = path.with_suffix(".tmp")
                torch.save({"version": self.version, "model": state}, staged)
                staged.replace(path)
        if self.lag_probe is not None:
            # Post-update version matches the JSONL step and checkpoint number.
            metrics.update(self.lag_probe.record(self.model, self.version))
        metrics["actor/policy_lag"] = [self.version - 1 - behavior_version]
        metrics["actor/learner_version"] = [self.version - 1]
        metrics["actor/behavior_version"] = [behavior_version]
        return DataProto(meta_info={"metrics": metrics})

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        if hdfs_path is not None:
            raise ValueError("The local chess worker does not support the HDFS checkpoint path")
        from torch.utils._pytree import tree_map

        path = Path(local_path)
        path.mkdir(parents=True, exist_ok=True)
        state = {
            "version": self.version, "lag": self.lag, "precision": self.config.model.forward_precision,
            "rollout_precision": self.rollout_precision,
            "loss_mode": self.treatment_identity["loss_mode"],
            "backward_precision": self.treatment_identity["backward_precision"],
            "treatment_identity": self.treatment_identity, "treatment_sha256": treatment_sha256(self.treatment_identity),
            "attention": self.attention_options.record(), "ref_attention": self.ref_attention_options.record(),
            "model": self._model_state(), "snapshots": self.snapshots,
            "rollout_rng": self.rollout.generator.get_state(),
            "validation_rng": self.validation_rng,
            "optimizer": tree_map(lambda x: x.detach().cpu() if isinstance(x, torch.Tensor) else x,
                                  self.optimizer.state_dict()),
            "scheduler": self.scheduler.state_dict(),
        }
        if self.lag_probe is not None:
            state["lag_probe"] = self.lag_probe.state_dict()
        staged = path / (self.checkpoint_name + ".tmp")
        torch.save(state, staged)
        staged.replace(path / self.checkpoint_name)

    def load_checkpoint(self, local_path, del_local_after_load=False):
        path = Path(local_path)
        state = torch.load(path / self.checkpoint_name, map_location="cpu", weights_only=True,
                           mmap=True if self.config.model.get("chess_ablation_arm") else None)
        step_dir = path.parent.name
        step = int(step_dir.removeprefix("global_step_")) if step_dir.startswith("global_step_") else None
        validate_checkpoint_identity(state, self.config, expected_step=step)
        version, snapshots = state["version"], state["snapshots"]
        if self.lag and set(snapshots) != set(range(max(0, version - self.lag), version + 1)):
            raise ValueError("Checkpoint has an incomplete behavior-version ring")
        self._loaded_behavior_version = None
        if self.lag_probe is not None:
            if "lag_probe" not in state:
                raise ValueError("Checkpoint lacks paired lag probe history")
            self.lag_probe.restore(state["lag_probe"], version)
        self.version = version
        self.snapshots = snapshots
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.rollout.generator.set_state(state["rollout_rng"])
        self.validation_rng = state.get("validation_rng", state["rollout_rng"])
        if self.diagnostics:
            self._previous_weights = state["model"]
            self._previous_logits = self._probe_logits()
