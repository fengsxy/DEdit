"""Attention-mask geometry for fixed-weight DEdit counterfactuals."""

from __future__ import annotations

import torch


def build_edit_attention_mask(
    *,
    cached_context: int,
    fresh_context: int,
    block_size: int,
    device: torch.device,
    mode: str,
) -> torch.Tensor:
    """Allow all causal context and control visibility within the edit block."""
    if min(cached_context, fresh_context, block_size) < 0:
        raise ValueError("attention-mask dimensions must be non-negative")
    if block_size == 0:
        raise ValueError("block_size must be positive")
    if mode not in {"bidirectional", "causal"}:
        raise ValueError(f"unsupported edit attention mode: {mode}")

    context = int(cached_context) + int(fresh_context)
    mask = torch.ones(
        (1, 1, int(block_size), context + int(block_size)),
        dtype=torch.bool,
        device=device,
    )
    if mode == "causal":
        mask[..., context:] = torch.tril(
            torch.ones(
                (block_size, block_size),
                dtype=torch.bool,
                device=device,
            )
        )
    return mask
