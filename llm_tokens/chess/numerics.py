"""Finite-value checks for chess experiments."""

import torch


def all_finite(tensor):
    return torch.isfinite(tensor.detach()).reshape(-1).all(dim=0)


@torch.no_grad()
def require_finite(tensors, *, step, phase, accelerator=None):
    """Report the first bad tensor on each affected rank and fail on all ranks."""
    flags = [(name, all_finite(tensor))
             for name, tensor in tensors if tensor is not None]
    require_finite_flags(flags, step=step, phase=phase, accelerator=accelerator)


def require_finite_flags(flags, *, step, phase, accelerator):
    if not flags:
        if accelerator is None:
            return
        first_bad = torch.full((1,), -1, device=accelerator.device, dtype=torch.int32)
    else:
        names, good = zip(*flags)
        good = torch.stack(good)
        indices = torch.arange(len(names), device=good.device, dtype=torch.int32)
        first_bad = torch.where(good, len(names), indices).amin(dim=0).reshape(1)
        first_bad = torch.where(first_bad == len(names), -1, first_bad)
    rank = 0 if accelerator is None else accelerator.process_index
    all_ranks = first_bad if accelerator is None else accelerator.gather(first_bad)
    results = all_ranks.tolist()
    bad_ranks = [index for index, value in enumerate(results) if value >= 0]
    if bad_ranks:
        if results[rank] >= 0:
            print(
                f"NONFINITE step={step} rank={rank} phase={phase} tensor={names[results[rank]]}",
                flush=True,
            )
        raise FloatingPointError(f"Nonfinite values at step {step}, phase {phase}, ranks {bad_ranks}")


class ModuleFiniteTrace:
    """Record activation and output-gradient finiteness without a host sync per hook."""

    def __init__(self, model):
        self.forward = []
        self.backward = []
        self.handles = []
        for name, module in model.named_modules():
            if name and (not any(module.children()) or name.endswith(".self_attn")):
                self.handles.append(module.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def record(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if isinstance(tensor, torch.Tensor):
                self.forward.append((name, all_finite(tensor)))
                if tensor.requires_grad:
                    def record_gradient(gradient):
                        self.backward.append((name, all_finite(gradient)))
                    tensor.register_hook(record_gradient)
        return record

    def close(self):
        for handle in self.handles:
            handle.remove()
