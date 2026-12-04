"""Single-host PyTorch/XLA worker group for the existing chess GRPO trainer."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, get_scheduler

from llm_tokens.chess.numerics import require_finite
from llm_tokens.chess.projection_precision import configure_xla, prepare_training_model
from llm_tokens.chess.xla_ops import restore_tied_embeddings
from verl import DataProto
from verl.trainer.ppo.chess_diagnostics import relative_l2
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.fsdp_workers import ActorRolloutRefWorker
from verl.workers.rollout.hf_rollout import XLATurnRollout


class LocalRolloutContext(nullcontext):
    timing = {}

    @staticmethod
    def preprocess_data(data):
        return data

    postprocess_data = preprocess_data


class XLAWorkerGroup:
    """Use the original chess turn loop and DP actor without CUDA or Ray GPU workers."""

    world_size = 1
    _is_rollout = True
    rollout_sharding_manager = LocalRolloutContext()

    def __init__(self, config, tokenizer):
        import torch_xla
        from torch_xla import runtime
        from torch_xla.distributed.spmd import Mesh

        runtime.use_spmd()
        configure_xla()
        count = runtime.global_runtime_device_count()
        if count != 4:
            raise ValueError(f"Expected a four-device XLA slice, found {count}")
        self.mesh = Mesh(np.arange(count), (count,), ("data",))
        self.device = torch_xla.device()
        self.xla = torch_xla
        self.config = config
        self.tokenizer = tokenizer
        self.lag = int(config.rollout.get("policy_lag", 0))
        self.version = 0
        self.snapshots = {}
        actor_cfg = OmegaConf.create(OmegaConf.to_container(config.actor, resolve=True))
        actor_cfg.ppo_mini_batch_size *= config.rollout.n
        self.micro_batch = actor_cfg.ppo_micro_batch_size_per_gpu
        if self.micro_batch % count or actor_cfg.ppo_mini_batch_size % self.micro_batch:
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
        self.actor = DataParallelPPOActor(actor_cfg, self.model, self.optimizer, xla_mesh=self.mesh)
        ref_model = self._model().requires_grad_(False) if actor_cfg.use_kl_loss else None
        self.reference = DataParallelPPOActor(actor_cfg, ref_model, xla_mesh=self.mesh) if ref_model else None
        behavior = self._model().requires_grad_(False) if self.lag else self.model
        self.rollout = XLATurnRollout(behavior, config.rollout, self.mesh)
        self.diagnostics = bool(actor_cfg.get("chess_diagnostics", False))
        self._publish()
        if self.diagnostics:
            tokens = tokenizer.encode("1. e4 e5 2. Nf3 Nc6 3. Bb5 a6", add_special_tokens=True)
            self._probe_tokens = torch.tensor([tokens], dtype=torch.long, device=self.device)
            self._previous_weights = self.snapshots.get(0) if self.lag else self._model_state()
            self._previous_logits = self._probe_logits()

    def _model(self, *, check_checkpoint=False):
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model.path, torch_dtype=torch.float32, attn_implementation="eager",
        )
        if check_checkpoint:
            require_finite(model.named_parameters(), step=0, phase="grpo_checkpoint")
        prepare_training_model(model, self.config.model.forward_precision, "adamw")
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
        version = max(0, self.version - self.lag)
        if self.lag:
            state = self._model_state() if prompts.meta_info.get("validate", False) else self.snapshots[version]
            self.rollout.module.load_state_dict(state)
        output = ActorRolloutRefWorker._generate_multi_turn_sequences(self, prompts)
        output.non_tensor_batch["behavior_version"] = np.full(
            len(output), self.version if prompts.meta_info.get("validate", False) else version, dtype=np.int64,
        )
        return output

    def _log_prob(self, data, actor, *, reference):
        data.meta_info.update(
            micro_batch_size=self.micro_batch, use_dynamic_bsz=False, temperature=self.config.rollout.temperature,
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
        expected = max(0, self.version - self.lag)
        if not np.all(data.non_tensor_batch["behavior_version"] == expected):
            raise RuntimeError(f"Expected rollout version {expected}")
        if len(data) != self.actor.config.ppo_mini_batch_size:
            raise ValueError("Lag requires one optimizer minibatch per rollout")
        self.actor.optimizer_updates = 0
        metrics = self.actor.update_policy(data)
        if self.actor.optimizer_updates != 1:
            raise RuntimeError("Lag requires one successful optimizer update per rollout")
        self.scheduler.step()
        self.xla.sync()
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
        metrics["actor/policy_lag"] = [self.version - 1 - expected]
        return DataProto(meta_info={"metrics": metrics})

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        if hdfs_path is not None:
            raise ValueError("The local XLA worker does not support the HDFS checkpoint path")
        from torch.utils._pytree import tree_map

        path = Path(local_path)
        path.mkdir(parents=True, exist_ok=True)
        state = {
            "version": self.version, "lag": self.lag, "precision": self.config.model.forward_precision,
            "model": self._model_state(), "snapshots": self.snapshots,
            "rollout_rng": self.rollout.generator.get_state(),
            "optimizer": tree_map(lambda x: x.detach().cpu() if isinstance(x, torch.Tensor) else x,
                                  self.optimizer.state_dict()),
            "scheduler": self.scheduler.state_dict(),
        }
        staged = path / "xla.tmp"
        torch.save(state, staged)
        staged.replace(path / "xla.pt")

    def load_checkpoint(self, local_path, del_local_after_load=False):
        state = torch.load(Path(local_path) / "xla.pt", map_location="cpu", weights_only=True)
        if state["lag"] != self.lag or state["precision"] != self.config.model.forward_precision:
            raise ValueError("Checkpoint precision or lag differs from the configured run")
        self.version = state["version"]
        self.snapshots = state["snapshots"]
        if self.lag and set(self.snapshots) != set(range(max(0, self.version - self.lag), self.version + 1)):
            raise ValueError("Checkpoint has an incomplete behavior-version ring")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.rollout.generator.set_state(state["rollout_rng"])
        if self.diagnostics:
            self._previous_weights = state["model"]
            self._previous_logits = self._probe_logits()
