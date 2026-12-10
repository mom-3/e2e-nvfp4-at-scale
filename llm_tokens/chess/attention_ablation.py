"""Per-model attention interventions for the pinned Qwen3 SDPA chess pilot."""

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward


@dataclass(frozen=True)
class AttentionOptions:
    backend: str = "native"
    compute_dtype: str = "native"
    key_extent: int = 0
    decode_tiling: str = "pilot"

    def record(self):
        """Preserve the on-disk identity of the original pilot geometry."""
        result = {"backend": self.backend, "compute_dtype": self.compute_dtype, "key_extent": self.key_extent}
        if self.decode_tiling != "pilot":
            result["decode_tiling"] = self.decode_tiling
        return result

    @classmethod
    def from_config(cls, cfg):
        result = cls(
            cfg.get("attn_backend", "native"),
            cfg.get("attn_compute_dtype", "native"),
            cfg.get("attn_key_extent", 0),
            cfg.get("attn_decode_tiling", "pilot"),
        )
        if result.backend not in ("native", "math") or result.compute_dtype not in ("native", "fp64"):
            raise ValueError(f"Unknown chess attention treatment: {result}")
        if result.key_extent not in (0, 2048):
            raise ValueError(f"Unsupported chess attention key extent: {result.key_extent}")
        if result.decode_tiling not in ("pilot", "bounded"):
            raise ValueError(f"Unknown math decode tiling: {result.decode_tiling}")
        if result.backend == "native" and result != cls():
            raise ValueError("The attention dtype, key-extent and tiling treatments require the math backend")
        return result


# The original long-query budget remains in force for every prefill, dense
# learner pass and differentiable invocation.
_CHUNK_ELEMENTS = 32 * 1024**2
_DECODE_WORKSPACE_BYTES = 2 * 1024**3


def _chunk_rows(options, heads, q_len, k_len, dim, *, grad_enabled, element_bytes):
    regular = max(1, _CHUNK_ELEMENTS // (heads * max(2048, k_len) * max(q_len, dim)))
    if options.decode_tiling != "bounded" or q_len != 1 or grad_enabled:
        return regular
    # Budget for the costlier of two treatments. A13 allocates full-width
    # low-precision padding plus math SDPA's FP32 intermediates. FP64
    # converts the real K/V extent after repeating low-precision GQA heads.
    # Using this envelope for every arm keeps the batch splits matched.
    fixed_width = max(2048, k_len)
    padded_kv = k_len * element_bytes + fixed_width * (element_bytes + 4)
    double_kv = k_len * (element_bytes + 8)
    if options.key_extent and options.compute_dtype == "fp64":
        double_kv = k_len * element_bytes + fixed_width * (element_bytes + 8)
    kv_bytes = 2 * heads * dim * max(padded_kv, double_kv)
    score_and_output_bytes = heads * (fixed_width * 24 + dim * 24)
    rows = max(1, min(64, _DECODE_WORKSPACE_BYTES // (kv_bytes + score_and_output_bytes)))
    # A small set of regular shapes reduces fragmentation in cached decode.
    return 1 << (rows.bit_length() - 1)


def _math_attention(q, k, v, mask, *, options, groups, scaling, is_causal):
    q_dtype = q.dtype
    k_len = k.size(-2)
    # Preserve HF 4.51.3's grouped-query repeat and mask slicing, including
    # one-query cached decode which can see all preceding cache entries.
    k = repeat_kv(k, groups).contiguous()
    v = repeat_kv(v, groups).contiguous()
    q = q.contiguous()
    if mask is not None and mask.ndim == 4:
        mask = mask[..., :k_len]

    if options.key_extent:
        extra = options.key_extent - k_len
        if extra < 0:
            raise ValueError(f"{k_len} keys exceed the configured extent {options.key_extent}")
        if extra:
            if mask is None:
                if is_causal:
                    # This is exactly SDPA's upper-left causal convention.
                    mask = torch.ones((q.size(-2), k_len), dtype=torch.bool, device=q.device).tril()
                else:
                    mask = torch.ones((1, k_len), dtype=torch.bool, device=q.device)
            elif is_causal:
                raise ValueError("Expected the HF explicit mask to already include causal visibility")
            mask = F.pad(mask, (0, extra), value=False if mask.dtype == torch.bool else -torch.inf)
            is_causal = False
            k = F.pad(k, (0, 0, 0, extra))
            v = F.pad(v, (0, 0, 0, extra))

    if options.compute_dtype == "fp64":
        q, k, v = q.double(), k.double(), v.double()
        if mask is not None and mask.is_floating_point():
            mask = mask.double()
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(q, k, v, mask, dropout_p=0.0, scale=scaling, is_causal=is_causal)
    return out.to(q_dtype)


def _dispatch(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    options = getattr(module, "_chess_attention_options", None)
    if options is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
        )
    if dropout != 0:
        raise ValueError("The deterministic chess attention treatments require zero attention dropout")
    if is_causal is None:
        is_causal = query.size(-2) > 1 and attention_mask is None
    math_fn = partial(
        _math_attention, options=options, groups=module.num_key_value_groups, scaling=scaling, is_causal=is_causal
    )
    batch, heads, q_len, dim = query.shape
    chunk_size = _chunk_rows(options, heads, q_len, key.size(-2), dim,
                             grad_enabled=torch.is_grad_enabled(), element_bytes=query.element_size())
    checkpoint_scores = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    pieces = []
    for start in range(0, batch, chunk_size):
        rows = slice(start, start + chunk_size)
        mask = attention_mask
        if mask is not None and mask.ndim == 4 and mask.size(0) == batch:
            mask = mask[rows]
        args = (query[rows], key[rows], value[rows], mask)
        if checkpoint_scores:
            # Math SDPA ordinarily saves an H x Q x K matrix per batch row
            # and layer. Recompute only this chunk during its own backward.
            out = checkpoint(math_fn, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            out = math_fn(*args)
        pieces.append(out)
    out = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
    return out.transpose(1, 2).contiguous(), None


def install_attention(model, options):
    """Keep HF mask construction and both projection paths on the 'sdpa' key."""
    if options == AttentionOptions():
        return
    import transformers
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS, Qwen3Attention

    if transformers.__version__ != "4.51.3" or model.config._attn_implementation != "sdpa":
        raise ValueError("Chess attention treatments require Transformers 4.51.3 with Qwen3 SDPA")
    if ALL_ATTENTION_FUNCTIONS["sdpa"] not in (sdpa_attention_forward, _dispatch):
        raise RuntimeError("Unexpected pre-existing SDPA dispatch override")
    layers = [m for m in model.modules() if isinstance(m, Qwen3Attention)]
    if not layers or len(layers) != model.config.num_hidden_layers:
        raise ValueError("Expected one Qwen3 attention module per decoder layer")
    for layer in layers:
        layer._chess_attention_options = options
    # Its module argument identifies the live policy. The unmarked frozen
    # reference uses the original HF implementation in this same process.
    ALL_ATTENTION_FUNCTIONS["sdpa"] = _dispatch
