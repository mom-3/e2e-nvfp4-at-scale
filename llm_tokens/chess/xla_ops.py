"""Static-shape masks for the original Qwen3 model on XLA."""

import torch


def causal_mask(attention_mask):
    width = attention_mask.size(-1)
    position = torch.arange(width, device=attention_mask.device)
    visible = (position[:, None] >= position[None, :]) & attention_mask[:, None, :].bool()
    return torch.where(visible.unsqueeze(1), 0., torch.finfo(torch.bfloat16).min).to(torch.bfloat16)


def expose_checkpoint_datasets(*loaders):
    """Expose the map-style dataset expected by Accelerate's checkpoint code."""
    for loader in loaders:
        if loader is not None and not hasattr(loader, "dataset"):
            loader.dataset = loader._loader.dataset


def restore_tied_embeddings(model):
    """XLA device placement can separate parameters tied on the host."""
    if model.config.tie_word_embeddings:
        model.tie_weights()
