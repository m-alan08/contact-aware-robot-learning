"""Attention steering of VTAM's action-expert cross-attention (C-007, docs/tactile_wam/TOUCH_PATHWAY.md).

Each action block i cross-attends (attn2) to one flat KV per layer: rearrange(buffer[i], '(b v) l c -> b (v l) c'),
so view v owns keys [v * L, (v + 1) * L) with L = 288 tokens per view (scripts/vtam/NOTES.md, X:635-657). The GelSight
view is last (keys 576-863 in the full arm).

BiasedCrossAttn adds a fixed bias log(alpha) to the attention logits of a chosen key set in chosen layers. That
multiplies the unnormalised attention weight of those keys by alpha before the softmax renormalises (alpha = 0:
knockout, alpha > 1: amplification). This is post-hoc attention steering in the sense of PASTA (Zhang et al. 2023);
no weights change. With bias None the original processor runs untouched.

Pure torch; no VTAM import, so the tests can check it against VTAM's own processor on CPU.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F

KNOCKOUT = -1.0e4  # the same additive mask value VTAM uses (X:702)


def view_keys(view: int, n_view: int, tokens_per_view: int) -> List[int]:
    """Key indices of one view in the action expert's flattened KV ('(b v) l c -> b (v l) c')."""
    assert 0 <= view < n_view
    return list(range(view * tokens_per_view, (view + 1) * tokens_per_view))


def bias_vector(n_keys: int, keys: Sequence[int], alpha: float) -> torch.Tensor:
    """Additive logit bias: log(alpha) on `keys`, 0 elsewhere (float32; cast at use)."""
    assert alpha >= 0
    b = torch.zeros(n_keys, dtype=torch.float32)
    b[list(keys)] = KNOCKOUT if alpha == 0 else math.log(alpha)
    return b


class BiasedCrossAttn:
    """Drop-in processor for one action block's attn2. bias None -> the wrapped original processor, unchanged."""

    def __init__(self, orig):
        self.orig = orig
        self.bias: Optional[torch.Tensor] = None

    # The explicit signature matters: VTAM's Attention.forward filters kwargs by inspecting processor.__call__.
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None,
                 n_view: int = 1, cross_view_attn: bool = False, return_attn_weights: bool = False):
        if self.bias is None:
            return self.orig(attn, hidden_states, encoder_hidden_states=encoder_hidden_states, attention_mask=attention_mask,
                             image_rotary_emb=image_rotary_emb, n_view=n_view, cross_view_attn=cross_view_attn,
                             return_attn_weights=return_attn_weights)
        # The action expert's cross-attention path only (X:858-866 -> AP:160-176): no mask, no RoPE, one "view".
        assert encoder_hidden_states is not None and attention_mask is None and image_rotary_emb is None
        assert n_view == 1 and not cross_view_attn and not return_attn_weights
        assert encoder_hidden_states.shape[1] == self.bias.numel(), (encoder_hidden_states.shape, self.bias.shape)
        # Same op order as LTXVideoAttentionProcessor2_0 (X:93-139).
        q = attn.norm_q(attn.to_q(hidden_states))
        k = attn.norm_k(attn.to_k(encoder_hidden_states))
        v = attn.to_v(encoder_hidden_states)
        q, k, v = (x.unflatten(2, (attn.heads, -1)).transpose(1, 2) for x in (q, k, v))
        mask = self.bias.to(device=q.device, dtype=q.dtype)[None, None, None, :]
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        h = h.transpose(1, 2).flatten(2, 3).to(q.dtype)
        return attn.to_out[1](attn.to_out[0](h))


def install(action_blocks) -> List[BiasedCrossAttn]:
    """One wrapper per block. VTAM passes ONE shared processor instance to every block (X:462), so the wrappers must be
    separate objects for per-layer biases."""
    hooks = []
    for blk in action_blocks:
        orig = blk.attn2.processor
        assert not isinstance(orig, BiasedCrossAttn), "already installed"
        h = BiasedCrossAttn(orig)
        blk.attn2.processor = h
        hooks.append(h)
    return hooks


def uninstall(action_blocks, hooks: List[BiasedCrossAttn]) -> None:
    for blk, h in zip(action_blocks, hooks):
        assert blk.attn2.processor is h
        blk.attn2.processor = h.orig


def set_bias(hooks: List[BiasedCrossAttn], layers: Sequence[int], bias: Optional[torch.Tensor]) -> None:
    """bias on the given layers, None (original processor) on every other layer."""
    ls = set(layers)
    for i, h in enumerate(hooks):
        h.bias = bias if i in ls else None


def clear(hooks: List[BiasedCrossAttn]) -> None:
    set_bias(hooks, [], None)
