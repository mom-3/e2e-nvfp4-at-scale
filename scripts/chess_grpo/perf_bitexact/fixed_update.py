"""Capture the first real GRPO minibatch once. Replay the actor update in fresh CUDA processes."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from omegaconf import OmegaConf


def tensor_hash(t):
    t = t.detach().contiguous().cpu()
    h = hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    return [str(t.dtype), list(t.shape), h]


def digest(obj):
    if isinstance(obj, torch.Tensor):
        return tensor_hash(obj)
    if isinstance(obj, dict):
        return {str(k): digest(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [digest(v) for v in obj]
    return obj


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def capture(config, directory):
    from verl.trainer.main_ppo import run_ppo
    from verl.workers.local_chess_workers import LocalChessWorkerGroup

    directory.mkdir(parents=True, exist_ok=False)
    config.trainer.default_local_dir = str(directory / "capture")
    config.trainer.chess_diagnostics_jsonl = str(directory / "capture-metrics.jsonl")
    config.trainer.resume_mode = "disable"
    config.trainer.val_before_train = False
    config.trainer.test_freq = -1
    config.trainer.save_freq = -1

    class Captured(Exception):
        pass

    def snapshot(worker, data):
        assert worker.version == 0 and len(data) == 128 and worker.lag == 0
        # Save all training inputs, including the true sampled IDs, old/ref logps, masks and advantages.
        data.to("cpu").save_to_disk(directory / "minibatch.pkl")
        # The regular learner serializer preserves FP32 masters, scheduler, all AdamW states and policy RNG.
        worker.save_checkpoint(str(directory / "preupdate"), global_step=0)
        OmegaConf.save(worker.config, directory / "worker.yaml", resolve=True)
        torch.save(dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), directory / "rng.pt")
        save_json(directory / "captured.json", dict(
            size=len(data), temperature=float(data.meta_info["temperature"]),
            fields={k: tensor_hash(v) for k,v in data.batch.items()},
            behavior_versions=list(map(int,data.non_tensor_batch["behavior_version"])),
        ))
        raise Captured

    LocalChessWorkerGroup.update_actor = snapshot
    try:
        run_ppo(config)
    except Captured:
        print(f"Captured real first-update fixture at {directory}", flush=True)
        return
    raise RuntimeError("Trainer did not reach the first actor update")


def replay(directory, output, deterministic, backend, raw_gradients, trace_sdpa, trace_logits, save_operators):
    from verl import DataProto
    from verl.utils import hf_tokenizer
    from verl.workers.cuda_chess_workers import CUDAChessWorkerGroup

    assert (directory / "captured.json").is_file() and not output.exists()
    if deterministic:
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8")
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
    worker_cfg = OmegaConf.load(directory / "worker.yaml")
    tokenizer = hf_tokenizer(worker_cfg.model.path, trust_remote_code=True)
    worker = CUDAChessWorkerGroup(worker_cfg, tokenizer)
    worker.load_checkpoint(str(directory / "preupdate"))
    data = DataProto.load_from_disk(directory / "minibatch.pkl")
    captured = json.loads((directory / "captured.json").read_text())
    assert captured["fields"] == {k:tensor_hash(v) for k,v in data.batch.items()}
    rng = torch.load(directory / "rng.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    parameters = dict(worker.model.named_parameters())
    pre = {name: tensor_hash(param) for name,param in parameters.items()}
    pre_optim = digest(worker.optimizer.state_dict())
    pre_scheduler = digest(worker.scheduler.state_dict())
    gradients = {}
    logits = []
    raw_logits, delta_logits = [], []
    if trace_logits:
        def observe_logits(module, inputs, value):
            if value.requires_grad:
                raw_logits.append(tensor_hash(value))
                def observe_gradient(derivative):
                    delta_logits.append(tensor_hash(derivative))
                value.register_hook(observe_gradient)
        worker.model.lm_head.register_forward_hook(observe_logits)

    # Observe after every real microbatch forward (8 per step) and immediately before grad clipping.
    original_micro = worker.actor._forward_micro_batch
    def observed_forward(*args, **kwargs):
        result = original_micro(*args, **kwargs)
        logits.append([tensor_hash(value) if isinstance(value,torch.Tensor) else None for value in result])
        return result

    original_step = worker.actor._optimizer_step
    def observed_step(*args, **kwargs):
        for name,param in parameters.items():
            gradients[name] = tensor_hash(param.grad) if param.grad is not None else None
        if raw_gradients:
            torch.save({k:p.grad.detach().cpu() for k,p in parameters.items() if p.grad is not None}, raw_gradients)
        return original_step(*args, **kwargs)
    worker.actor._forward_micro_batch = observed_forward
    worker.actor._optimizer_step = observed_step

    if save_operators:
        from kernel_replay import capture_operators
        capture_operators(save_operators, worker.model.config.num_hidden_layers)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    backends = {"efficient": SDPBackend.EFFICIENT_ATTENTION, "flash": SDPBackend.FLASH_ATTENTION, "math": SDPBackend.MATH}
    backend_context = sdpa_kernel(backends[backend]) if backend != "auto" else nullcontext()
    if trace_sdpa:
        from torch.profiler import ProfilerActivity, profile
        profiler = profile(activities=[ProfilerActivity.CPU])  # ATen dispatch names establish selected SDPA backend.
    else:
        profiler = nullcontext()
    with backend_context, profiler as events:
        result = worker.update_actor(data)
        torch.cuda.synchronize()
    kernels = sorted({e.key for e in events.key_averages() if "attention" in e.key or "embedding" in e.key}) if events else []
    report = dict(
        config=dict(deterministic=deterministic, backend=backend, workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
                    allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"), torch=str(torch.__version__),
                    flags={k:v for k,v in os.environ.items() if k.startswith("CHESS_BITEXACT_")}),
        captured_fields=captured["fields"], pre_model=pre, pre_optimizer=pre_optim, pre_scheduler=pre_scheduler,
        forward_microbatches=logits, full_logits=raw_logits, dlogits=delta_logits, grad_preclip=gradients,
        post_model={n:tensor_hash(p) for n,p in parameters.items()}, post_optimizer=digest(worker.optimizer.state_dict()),
        post_scheduler=digest(worker.scheduler.state_dict()), post_cpu_rng=tensor_hash(torch.get_rng_state()),
        post_cuda_rng=tensor_hash(torch.cuda.get_rng_state()), grad_norm=result.meta_info["metrics"]["actor/grad_norm"],
        kernels=kernels,
    )
    assert len(logits) == 8 and len(gradients) == len(parameters)
    save_json(output, report)
    print(f"grads={len(gradients)} microbatches={len(logits)} grad_norm={report['grad_norm']} output={output}", flush=True)


def compare(paths):
    a,b = [json.loads(x.read_text()) for x in paths]
    fields = [k for k in a if k not in ("config", "kernels")]
    exact = {k:a[k] == b[k] for k in fields}
    changed = {k:[n for n in a[k] if a[k][n] != b[k][n]] for k in ("grad_preclip","post_model")}
    print(json.dumps(dict(fields=exact, changed=changed, grad_norm=[a["grad_norm"],b["grad_norm"]],
                          kernels=[a["kernels"],b["kernels"]]),indent=2))
    return all(exact.values())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="op",required=True)
    cap=sub.add_parser("capture")
    cap.add_argument("--config",type=Path,required=True)
    cap.add_argument("--fixture",type=Path,required=True)
    rep=sub.add_parser("replay")
    rep.add_argument("--fixture",type=Path,required=True)
    rep.add_argument("--out",type=Path,required=True)
    rep.add_argument("--deterministic",action="store_true")
    rep.add_argument("--sdpa",choices=("auto","efficient","flash","math"),default="auto")
    rep.add_argument("--save-gradients",type=Path)
    rep.add_argument("--trace-sdpa",action="store_true")
    rep.add_argument("--trace-logits",action="store_true")
    rep.add_argument("--save-operators",type=Path)
    cmp=sub.add_parser("compare")
    cmp.add_argument("results",type=Path,nargs=2)
    args=p.parse_args()
    if args.op=="compare":
        sys.exit(0 if compare(args.results) else 3)
    if getattr(args,"deterministic",False):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if args.op=="capture":
        capture(OmegaConf.load(args.config),args.fixture)
    else:
        replay(args.fixture,args.out,args.deterministic,args.sdpa,args.save_gradients,args.trace_sdpa,args.trace_logits,args.save_operators)
