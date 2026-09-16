"""Matched four-cell CE training on proposals from one frozen DFlash model."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def create_sdpa_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    seq_len: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Expose target context before each anchor and its bidirectional block."""
    batch_size, num_blocks = anchor_positions.shape
    query_len = num_blocks * block_size
    key_value_len = seq_len + query_len

    query_indices = torch.arange(query_len, device=device).view(1, 1, -1, 1)
    key_value_indices = torch.arange(key_value_len, device=device).view(
        1, 1, 1, -1
    )
    query_block_ids = query_indices // block_size
    expanded_anchors = anchor_positions.view(
        batch_size, 1, num_blocks, 1
    ).repeat_interleave(block_size, dim=2)

    context_visible = (key_value_indices < seq_len) & (
        key_value_indices < expanded_anchors
    )
    is_draft_key = key_value_indices >= seq_len
    draft_block_ids = (key_value_indices - seq_len) // block_size
    same_draft_block = is_draft_key & (query_block_ids == draft_block_ids)
    valid_block = block_keep_mask.view(
        batch_size, 1, num_blocks, 1
    ).repeat_interleave(block_size, dim=2)
    return (context_visible | same_draft_block) & valid_block


def anchor_seed_for_step(base_seed: int, global_step: int, rank: int) -> int:
    """Map a training coordinate to a local RNG seed independent of model RNG."""
    modulus = (1 << 63) - 1
    return (
        int(base_seed)
        + 1_000_003 * int(global_step)
        + 97_409 * int(rank)
    ) % modulus


def sample_anchor_positions(
    loss_mask: torch.Tensor,
    block_size: int,
    num_anchors: int,
    base_seed: int,
    global_step: int,
    rank: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample anchors from a step/rank-local generator."""
    _, seq_len = loss_mask.shape
    device = loss_mask.device
    max_anchor = max(seq_len - block_size, 0)
    valid = loss_mask[:, : max_anchor + 1] > 0.5
    valid_counts = valid.sum(dim=1)
    max_blocks = min(num_anchors, int(valid_counts.max().item()) - 1)
    if max_blocks <= 0:
        raise ValueError("sample has no valid training anchors")

    generator = torch.Generator(device=device)
    generator.manual_seed(
        anchor_seed_for_step(base_seed, global_step, rank)
    )
    random_values = torch.rand(
        valid.shape,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    random_values = torch.where(
        valid, random_values, torch.full_like(random_values, 2.0)
    )
    indices = torch.arange(max_anchor + 1, device=device).unsqueeze(0)
    indices = indices.expand(loss_mask.shape[0], -1)
    random_order = random_values.argsort(dim=1)
    candidates = torch.gather(indices, 1, random_order)
    anchors = candidates[:, :max_blocks].sort(dim=1).values

    keep_mask = torch.arange(max_blocks, device=device).unsqueeze(0)
    keep_mask = keep_mask < valid_counts.unsqueeze(1).clamp(max=max_blocks)
    anchors = torch.where(keep_mask, anchors, torch.zeros_like(anchors))
    return anchors, keep_mask


def build_m2t_canvas(
    input_ids: torch.Tensor,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    block_size: int,
    mask_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create an anchor plus all-mask canvas without reading future tokens."""
    _, seq_len = input_ids.shape
    safe_anchors = anchor_positions.clamp(0, seq_len - 1)
    anchor_tokens = torch.gather(input_ids, 1, safe_anchors)
    anchor_tokens = torch.where(
        block_keep_mask,
        anchor_tokens,
        torch.full_like(anchor_tokens, mask_token_id),
    )
    canvas = torch.full(
        (*anchor_positions.shape, block_size),
        mask_token_id,
        dtype=torch.long,
        device=input_ids.device,
    )
    canvas[:, :, 0] = anchor_tokens
    return canvas, anchor_tokens


def build_gt_preserve_canvas(
    anchor_tokens: torch.Tensor,
    proposal_predictions: torch.Tensor,
    proposal_max_probs: torch.Tensor,
    target_ids: torch.Tensor,
    block_keep_mask: torch.Tensor,
    mask_token_id: int,
    threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fill high-confidence frozen-A positions with GT and keep the rest raw."""
    valid_blocks = block_keep_mask.unsqueeze(-1)
    high_conf = (proposal_max_probs > threshold) & valid_blocks
    canvas = torch.where(high_conf, target_ids, proposal_predictions)
    canvas[:, :, 0] = anchor_tokens
    canvas = torch.where(
        valid_blocks,
        canvas,
        torch.full_like(canvas, mask_token_id),
    )
    overwritten = high_conf & (proposal_predictions != target_ids)
    return canvas, high_conf, overwritten


def build_raw_canvas(
    anchor_tokens: torch.Tensor,
    proposal_predictions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    mask_token_id: int,
) -> torch.Tensor:
    """Use raw frozen proposals, replacing only position zero with the anchor."""
    canvas = proposal_predictions.clone()
    canvas[:, :, 0] = anchor_tokens
    return torch.where(
        block_keep_mask.unsqueeze(-1),
        canvas,
        torch.full_like(canvas, mask_token_id),
    )


def gather_targets_and_weights(
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    block_size: int,
    loss_decay_gamma: Optional[float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather same-position labels and the shared M2T/T2T loss weights."""
    _, seq_len = input_ids.shape
    offsets = torch.arange(
        block_size, device=input_ids.device
    ).view(1, 1, -1)
    label_indices = anchor_positions.unsqueeze(-1) + offsets
    in_bounds = label_indices < seq_len
    safe_indices = label_indices.clamp(0, seq_len - 1)

    expanded_ids = input_ids.unsqueeze(1).expand(
        -1, anchor_positions.shape[1], -1
    )
    target_ids = torch.gather(expanded_ids, 2, safe_indices)
    expanded_loss_mask = loss_mask.unsqueeze(1).expand_as(expanded_ids)
    gathered_loss_mask = torch.gather(
        expanded_loss_mask, 2, safe_indices
    ).float()

    positions = torch.arange(
        block_size, device=input_ids.device
    ).view(1, 1, -1)
    weights = (
        block_keep_mask.unsqueeze(-1).float()
        * in_bounds.float()
        * (positions > 0).float()
        * gathered_loss_mask
    )
    if loss_decay_gamma is not None and loss_decay_gamma > 0:
        decay = torch.exp(
            -(positions - 1).clamp(min=0).float() / loss_decay_gamma
        )
        weights = weights * decay
    return target_ids, weights


def weighted_checksum(
    values: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Return a compact integer trajectory fingerprint."""
    flat_values = values.long().flatten()
    factors = torch.arange(
        1, flat_values.numel() + 1, device=values.device, dtype=torch.long
    )
    if valid_mask is None:
        flat_mask = torch.ones_like(flat_values)
    else:
        flat_mask = valid_mask.long().flatten()
    return (flat_values * factors * flat_mask).sum()


class MatchedObjectiveTrainingModel(nn.Module):
    """Train the raw/GT-Preserve by T2T-only/joint CE factorial."""

    MODES = {
        "t2t_only",
        "joint_fixed",
        "gt_t2t_only",
        "gt_joint_fixed",
    }

    def __init__(
        self,
        proposal_model: nn.Module,
        trainable_model: nn.Module,
        target_lm_head: nn.Module,
        target_embed_tokens: nn.Module,
        mask_token_id: int,
        mode: str,
        num_anchors: int = 256,
        loss_decay_gamma: Optional[float] = 7.0,
        anchor_seed: int = 314159,
        gt_preserve_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {sorted(self.MODES)}")

        proposal_model.requires_grad_(False)
        target_lm_head.requires_grad_(False)
        target_embed_tokens.requires_grad_(False)

        # Keep frozen modules outside FSDP state and checkpoint traversal.
        object.__setattr__(self, "proposal_model", proposal_model)
        object.__setattr__(self, "lm_head", target_lm_head)
        object.__setattr__(self, "embed_tokens", target_embed_tokens)
        self.trainable_model = trainable_model

        self.block_size = int(proposal_model.block_size)
        self.mask_token_id = int(mask_token_id)
        self.mode = mode
        self.num_anchors = int(num_anchors)
        self.loss_decay_gamma = loss_decay_gamma
        self.anchor_seed = int(anchor_seed)
        self.gt_preserve_threshold = float(gt_preserve_threshold)
        if not 0.0 < self.gt_preserve_threshold < 1.0:
            raise ValueError("gt_preserve_threshold must be in (0, 1)")

        if int(trainable_model.block_size) != self.block_size:
            raise ValueError("proposal/trainable block-size mismatch")
        if int(proposal_model.mask_token_id) != self.mask_token_id:
            raise ValueError("proposal mask-token mismatch")
        if int(trainable_model.mask_token_id) != self.mask_token_id:
            raise ValueError("trainable mask-token mismatch")
        if list(proposal_model.target_layer_ids) != list(
            trainable_model.target_layer_ids
        ):
            raise ValueError("proposal/trainable target-layer mismatch")

    @staticmethod
    def _position_ids(
        anchor_positions: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        offsets = torch.arange(
            block_size, device=anchor_positions.device
        ).view(1, 1, -1)
        return (anchor_positions.unsqueeze(-1) + offsets).flatten(1)

    def _draft_logits(
        self,
        model: nn.Module,
        canvas: torch.Tensor,
        full_positions: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_blocks, block_size = canvas.shape
        output = model(
            position_ids=full_positions,
            noise_embedding=self.embed_tokens(canvas.flatten(1)),
            target_hidden=hidden_states,
            attention_mask=attention_mask,
        )
        return self.lm_head(output).reshape(
            batch_size, num_blocks, block_size, -1
        )

    @staticmethod
    def _cross_entropy(
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        loss_per_token = F.cross_entropy(
            logits.flatten(0, 2),
            target_ids.flatten(),
            reduction="none",
        ).view_as(target_ids)
        return (loss_per_token * weights).sum() / (weights.sum() + 1e-6)

    @staticmethod
    def _accuracy(
        predictions: torch.Tensor,
        target_ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        valid = weights > 0
        return (
            ((predictions == target_ids) & valid).sum().float()
            / (valid.sum() + 1e-6)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        global_step: int,
        rank: int,
    ):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        anchors, keep_mask = sample_anchor_positions(
            loss_mask=loss_mask,
            block_size=self.block_size,
            num_anchors=self.num_anchors,
            base_seed=self.anchor_seed,
            global_step=global_step,
            rank=rank,
        )
        num_blocks = anchors.shape[1]
        context_positions = torch.arange(
            seq_len, device=device
        ).unsqueeze(0).expand(batch_size, -1)
        draft_positions = self._position_ids(anchors, self.block_size)
        full_positions = torch.cat(
            [context_positions, draft_positions], dim=1
        )
        attention_mask = create_sdpa_mask(
            anchors,
            keep_mask,
            seq_len,
            self.block_size,
            device,
        )
        m2t_canvas, anchor_tokens = build_m2t_canvas(
            input_ids,
            anchors,
            keep_mask,
            self.block_size,
            self.mask_token_id,
        )
        target_ids, weights = gather_targets_and_weights(
            input_ids,
            loss_mask,
            anchors,
            keep_mask,
            self.block_size,
            self.loss_decay_gamma,
        )

        with torch.no_grad():
            self.proposal_model.eval()
            proposal_logits = self._draft_logits(
                self.proposal_model,
                m2t_canvas,
                full_positions,
                hidden_states,
                attention_mask,
            )
            proposal_predictions = torch.argmax(proposal_logits, dim=-1)
            proposal_max_probs = torch.softmax(
                proposal_logits, dim=-1
            ).max(dim=-1).values
            del proposal_logits

        valid = weights > 0
        high_conf = (
            (proposal_max_probs > self.gt_preserve_threshold)
            & keep_mask.unsqueeze(-1)
        )
        overwritten = high_conf & (proposal_predictions != target_ids)
        uses_gt_preserve = self.mode.startswith("gt_")
        if uses_gt_preserve:
            t2t_canvas, applied_high_conf, applied_overwritten = (
                build_gt_preserve_canvas(
                    anchor_tokens,
                    proposal_predictions,
                    proposal_max_probs,
                    target_ids,
                    keep_mask,
                    self.mask_token_id,
                    self.gt_preserve_threshold,
                )
            )
            if not torch.equal(high_conf, applied_high_conf):
                raise RuntimeError("GT-Preserve confidence-mask drift")
            if not torch.equal(overwritten, applied_overwritten):
                raise RuntimeError("GT-Preserve overwrite-mask drift")
        else:
            t2t_canvas = build_raw_canvas(
                anchor_tokens,
                proposal_predictions,
                keep_mask,
                self.mask_token_id,
            )
        # This common forward occurs first in both modes.
        t2t_logits = self._draft_logits(
            self.trainable_model,
            t2t_canvas,
            full_positions,
            hidden_states,
            attention_mask,
        )
        t2t_loss = self._cross_entropy(t2t_logits, target_ids, weights)
        t2t_predictions = torch.argmax(t2t_logits, dim=-1)

        m2t_loss = t2t_loss.new_zeros(())
        m2t_accuracy = t2t_loss.new_zeros(())
        if self.mode in {"joint_fixed", "gt_joint_fixed"}:
            m2t_logits = self._draft_logits(
                self.trainable_model,
                m2t_canvas,
                full_positions,
                hidden_states,
                attention_mask,
            )
            m2t_loss = self._cross_entropy(m2t_logits, target_ids, weights)
            m2t_predictions = torch.argmax(m2t_logits, dim=-1)
            m2t_accuracy = self._accuracy(
                m2t_predictions, target_ids, weights
            )

        total_loss = t2t_loss + m2t_loss
        with torch.no_grad():
            t2t_accuracy = self._accuracy(
                t2t_predictions, target_ids, weights
            )
            proposal_accuracy = self._accuracy(
                proposal_predictions, target_ids, weights
            )
            change_rate = (
                ((t2t_predictions != proposal_predictions) & valid)
                .sum()
                .float()
                / (valid.sum() + 1e-6)
            )
            gt_fill_rate = (
                (high_conf & valid).sum().float()
                / (valid.sum() + 1e-6)
                if uses_gt_preserve
                else total_loss.new_zeros(())
            )
            gt_overwrite_rate = (
                (overwritten & valid).sum().float()
                / (valid.sum() + 1e-6)
                if uses_gt_preserve
                else total_loss.new_zeros(())
            )
            quantized_confidence = torch.round(
                proposal_max_probs.float() * 1_000_000
            ).long()
            checksums = torch.stack(
                [
                    weighted_checksum(input_ids),
                    weighted_checksum(anchors, keep_mask),
                    weighted_checksum(
                        proposal_predictions,
                        keep_mask.unsqueeze(-1).expand_as(
                            proposal_predictions
                        ),
                    ),
                    weighted_checksum(quantized_confidence, valid),
                    weighted_checksum(
                        t2t_canvas,
                        keep_mask.unsqueeze(-1).expand_as(t2t_canvas),
                    ),
                ]
            )

        return (
            total_loss,
            m2t_loss,
            t2t_loss,
            m2t_accuracy,
            t2t_accuracy,
            proposal_accuracy,
            change_rate,
            gt_fill_rate,
            gt_overwrite_rate,
            checksums,
        )
