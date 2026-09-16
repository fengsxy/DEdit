# coding=utf-8
"""DFlash Training Wrapper."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from specforge.modeling.draft.dflash import DFlashDraftModel

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask

    FLEX_ATTENTION_AVAILABLE = True
except ImportError:
    FLEX_ATTENTION_AVAILABLE = False
    BlockMask = None
    create_block_mask = None


_VALID_LOSS_TYPES = {
    "dflash",
    "dpace",
    "dpace-cumulative-confidence-only",
    "dpace-continuation-value-only",
}
_DPACE_LOSS_TYPES = _VALID_LOSS_TYPES - {"dflash"}
_VALID_ATTENTION_MODES = {"bidirectional", "causal"}
_VALID_L1_SCOPES = {"all", "high_conf", "overwrite"}
_VALID_L1_PASSES = {"pass1", "pass2", "both"}


def gather_causal_teacher_hidden(
    last_hidden_states: torch.Tensor,
    label_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather the target state that causally predicts each sampled label."""
    if last_hidden_states.ndim != 3:
        raise ValueError(
            "last_hidden_states must have shape [batch, seq_len, hidden_size]"
        )
    if label_indices.ndim != 3:
        raise ValueError("label_indices must have shape [batch, blocks, block_size]")
    if last_hidden_states.size(0) != label_indices.size(0):
        raise ValueError(
            "teacher hidden states and label indices have different batches"
        )

    batch_size, num_blocks, block_size = label_indices.shape
    hidden_size = last_hidden_states.size(-1)
    teacher_positions = (label_indices - 1).clamp(
        min=0, max=last_hidden_states.size(1) - 1
    )
    flat_positions = teacher_positions.view(batch_size, -1)
    gathered = torch.gather(
        last_hidden_states,
        1,
        flat_positions.unsqueeze(-1).expand(-1, -1, hidden_size),
    )
    return gathered.view(batch_size, num_blocks, block_size, hidden_size)


def probability_l1_per_token(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> torch.Tensor:
    """Return the full vocabulary L1 distance for each token."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "student and teacher logits must have identical shapes, got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )

    student_prob = F.softmax(student_logits.float(), dim=-1)
    teacher_prob = F.softmax(teacher_logits.float(), dim=-1)
    return (student_prob - teacher_prob).abs().sum(dim=-1)


def build_l1_token_mask(
    scope: str,
    valid_mask: torch.Tensor,
    high_conf_mask: Optional[torch.Tensor] = None,
    overwrite_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Select L1 positions while retaining the original valid-token boundary."""
    if scope not in _VALID_L1_SCOPES:
        raise ValueError(
            f"l1_scope={scope!r}; must be one of {sorted(_VALID_L1_SCOPES)}"
        )

    valid_mask = valid_mask.bool()
    if scope == "all":
        return valid_mask
    if high_conf_mask is None:
        raise ValueError(f"l1_scope={scope!r} requires pass-1 confidence")
    if scope == "high_conf":
        return valid_mask & high_conf_mask.bool()
    if overwrite_mask is None:
        raise ValueError("l1_scope='overwrite' requires the true-overwrite mask")
    return valid_mask & overwrite_mask.bool()


def combine_ce_and_l1(
    ce_loss: torch.Tensor,
    l1_loss: torch.Tensor,
    ce_alpha: float,
    l1_alpha: float,
) -> torch.Tensor:
    """Combine losses while preserving the exact CE path when L1 is disabled."""
    if l1_alpha == 0.0 and ce_alpha == 1.0:
        return ce_loss
    return ce_alpha * ce_loss + l1_alpha * l1_loss


def create_dflash_sdpa_mask(
    anchor_positions,
    block_keep_mask,
    S,
    block_size,
    device,
    intra_block_mode="bidirectional",
):
    if intra_block_mode not in _VALID_ATTENTION_MODES:
        raise ValueError(
            f"intra_block_mode={intra_block_mode!r}; "
            f"must be one of {sorted(_VALID_ATTENTION_MODES)}"
        )

    B, N = anchor_positions.shape
    Q_LEN = N * block_size
    KV_LEN = S + N * block_size

    q_indices = torch.arange(Q_LEN, device=device).view(1, 1, -1, 1)  # (1, 1, Q_LEN, 1)
    kv_indices = torch.arange(KV_LEN, device=device).view(
        1, 1, 1, -1
    )  # (1, 1, 1, KV_LEN)

    q_block_ids = q_indices // block_size

    anchor_expanded = anchor_positions.view(B, 1, N, 1).repeat_interleave(
        block_size, dim=2
    )

    mask_context = (kv_indices < S) & (kv_indices < anchor_expanded)

    is_draft = kv_indices >= S
    kv_block_ids = (kv_indices - S) // block_size
    mask_draft = is_draft & (q_block_ids == kv_block_ids)
    if intra_block_mode == "causal":
        q_offsets = q_indices % block_size
        kv_offsets = (kv_indices - S) % block_size
        mask_draft = mask_draft & (kv_offsets <= q_offsets)

    valid_block = block_keep_mask.view(B, 1, N, 1).repeat_interleave(block_size, dim=2)

    final_mask = (mask_context | mask_draft) & valid_block
    return final_mask


def create_dflash_block_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    S: int,
    block_size: int,
    device: torch.device,
    intra_block_mode: str = "bidirectional",
):
    """Construct Flex Attention BlockMask for DFlash training.

    KV: [Context (S tokens) | Block_0 | Block_1 | ... | Block_{n-1}]
    Q:  [Block_0 | Block_1 | ... | Block_{n-1}]

    Rules:
      1. Each block sees context strictly before its anchor (kv_idx < anchor_pos).
      2. Intra-block attention follows intra_block_mode.
      3. Different blocks are invisible to each other.
      4. Invalid blocks (block_keep_mask=False) see nothing.
    """
    if intra_block_mode not in _VALID_ATTENTION_MODES:
        raise ValueError(
            f"intra_block_mode={intra_block_mode!r}; "
            f"must be one of {sorted(_VALID_ATTENTION_MODES)}"
        )

    def dflash_mask_mod(b, h, q_idx, kv_idx):
        q_block_id = q_idx // block_size
        safe_q_block_id = q_block_id.clamp(max=N - 1)
        anchor_pos = anchor_positions[b, safe_q_block_id]

        is_context = kv_idx < S
        # Strictly less than: matches inference where target_hidden[anchor_pos]
        # is not available as context.
        mask_context = is_context & (kv_idx < anchor_pos)

        is_draft = kv_idx >= S
        kv_block_id = (kv_idx - S) // block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)
        if intra_block_mode == "causal":
            q_offset = q_idx % block_size
            kv_offset = (kv_idx - S) % block_size
            mask_draft = mask_draft & (kv_offset <= q_offset)

        is_valid_block = block_keep_mask[b, safe_q_block_id]
        in_bounds = q_block_id < N
        return (mask_context | mask_draft) & is_valid_block & in_bounds

    B, N = anchor_positions.shape
    Q_LEN = N * block_size
    KV_LEN = S + N * block_size

    return create_block_mask(
        dflash_mask_mod, B=B, H=None, Q_LEN=Q_LEN, KV_LEN=KV_LEN, device=device
    )


class OnlineDFlashModel(nn.Module):
    """DFlash online training wrapper with DFlash and D-PACE losses."""

    def __init__(
        self,
        draft_model: DFlashDraftModel,
        target_lm_head: nn.Module,
        target_embed_tokens: nn.Module,
        mask_token_id: int,
        block_size: int = 16,
        attention_backend: str = "flex_attention",
        num_anchors: int = 512,
        loss_decay_gamma: Optional[float] = None,
        loss_type: str = "dflash",
        dpace_alpha: float = 0.5,
        oput: bool = False,
        oput_mode: str = "standard",
        oput_conf_threshold: float = 0.5,
        oput_pass1_loss: str = "high",
        oput_pass2_loss: str = "low",
        oput_pass2_fill: str = "mask",
        oput_mixed_threshold: float = 0.2,
        pass1_attention_mode: str = "bidirectional",
        pass2_attention_mode: str = "bidirectional",
        ce_alpha: float = 1.0,
        l1_alpha: float = 0.0,
        l1_scope: str = "all",
        l1_pass: str = "both",
        l1_token_chunk_size: int = 64,
    ):
        super().__init__()
        if loss_type not in _VALID_LOSS_TYPES:
            raise ValueError(
                f"loss_type={loss_type!r}; must be one of {sorted(_VALID_LOSS_TYPES)}"
            )
        if not 0.0 <= dpace_alpha <= 1.0:
            raise ValueError(f"dpace_alpha must be in [0, 1], got {dpace_alpha}")
        if oput_pass1_loss not in {"all", "high"}:
            raise ValueError(
                "oput_pass1_loss must be 'all' or 'high', " f"got {oput_pass1_loss!r}"
            )
        if oput_pass2_loss not in {"all", "low"}:
            raise ValueError(
                "oput_pass2_loss must be 'all' or 'low', " f"got {oput_pass2_loss!r}"
            )
        for name, mode in (
            ("pass1_attention_mode", pass1_attention_mode),
            ("pass2_attention_mode", pass2_attention_mode),
        ):
            if mode not in _VALID_ATTENTION_MODES:
                raise ValueError(
                    f"{name}={mode!r}; "
                    f"must be one of {sorted(_VALID_ATTENTION_MODES)}"
                )
        if ce_alpha < 0:
            raise ValueError(f"ce_alpha must be non-negative, got {ce_alpha}")
        if l1_alpha < 0:
            raise ValueError(f"l1_alpha must be non-negative, got {l1_alpha}")
        if ce_alpha == 0 and l1_alpha == 0:
            raise ValueError("at least one of ce_alpha and l1_alpha must be positive")
        if l1_scope not in _VALID_L1_SCOPES:
            raise ValueError(
                f"l1_scope={l1_scope!r}; must be one of {sorted(_VALID_L1_SCOPES)}"
            )
        if l1_pass not in _VALID_L1_PASSES:
            raise ValueError(
                f"l1_pass={l1_pass!r}; must be one of {sorted(_VALID_L1_PASSES)}"
            )
        if l1_token_chunk_size <= 0:
            raise ValueError(
                "l1_token_chunk_size must be positive, " f"got {l1_token_chunk_size}"
            )
        if l1_alpha > 0 and loss_type != "dflash":
            raise ValueError(
                "probability L1 is implemented only for loss_type='dflash'"
            )
        if (
            l1_alpha > 0
            and l1_scope != "all"
            and (not oput or oput_mode != "gt_guided")
        ):
            raise ValueError("L1 scopes high_conf and overwrite require GT-guided OPUT")
        if l1_alpha > 0 and l1_pass in {"pass2", "both"} and not oput:
            raise ValueError("pass-2 probability L1 requires OPUT")

        self.draft_model = draft_model
        self.lm_head = target_lm_head
        self.embed_tokens = target_embed_tokens
        self.block_size = block_size
        self.mask_token_id = mask_token_id
        self.attention_backend = attention_backend
        self.num_anchors = num_anchors
        self.loss_decay_gamma = loss_decay_gamma
        self.loss_type = loss_type
        self.dpace_alpha = dpace_alpha
        self.oput = oput
        self.oput_mode = oput_mode
        self.oput_conf_threshold = oput_conf_threshold
        self.oput_pass1_loss = oput_pass1_loss
        self.oput_pass2_loss = oput_pass2_loss
        self.oput_pass2_fill = oput_pass2_fill
        self.oput_mixed_threshold = oput_mixed_threshold
        self.pass1_attention_mode = pass1_attention_mode
        self.pass2_attention_mode = pass2_attention_mode
        self.ce_alpha = ce_alpha
        self.l1_alpha = l1_alpha
        self.l1_scope = l1_scope
        self.l1_pass = l1_pass
        self.l1_token_chunk_size = l1_token_chunk_size

        self._cached_block_mask: Optional[BlockMask] = None
        self._cached_seq_len: Optional[int] = None
        self._cached_bsz: Optional[int] = None

    def _sample_anchor_positions(
        self, seq_len: int, loss_mask: torch.Tensor, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Randomly sample anchor positions per sample; returns (anchors, keep_mask)."""
        bs = self.block_size
        bsz = loss_mask.shape[0]
        max_anchor = max(seq_len - bs, 0)

        valid = loss_mask[:, : max_anchor + 1] > 0.5
        valid_counts = valid.sum(dim=1)
        max_n = min(self.num_anchors, int(valid_counts.max().item()) - 1)

        if max_n <= 0:
            raise ValueError("should preprocess the data.")

        indices = (
            torch.arange(max_anchor + 1, device=device).unsqueeze(0).expand(bsz, -1)
        )
        masked_indices = torch.where(
            valid, indices, torch.tensor(seq_len + 1, device=device)
        )

        random_vals = torch.rand(bsz, max_anchor + 1, device=device)
        random_vals = torch.where(valid, random_vals, torch.tensor(2.0, device=device))

        _, sorted_idx = random_vals.sort(dim=1)
        gathered = torch.gather(masked_indices, 1, sorted_idx)
        anchors = gathered[:, :max_n].sort(dim=1).values

        keep_mask = torch.arange(max_n, device=device).unsqueeze(
            0
        ) < valid_counts.unsqueeze(1).clamp(max=max_n)
        anchors = torch.where(
            keep_mask, anchors, torch.tensor(0, dtype=torch.long, device=device)
        )

        return anchors, keep_mask

    def prepare_noise_input(
        self, input_ids: torch.Tensor, block_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Prepare noise input: first token of each block is real, rest are MASK."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if block_ids is not None:
            is_block_start = torch.ones(bsz, seq_len, dtype=torch.bool, device=device)
            is_block_start[:, 1:] = block_ids[:, 1:] != block_ids[:, :-1]
        else:
            positions = torch.arange(seq_len, device=device)
            is_block_start = (positions % self.block_size) == 0
            is_block_start = is_block_start.unsqueeze(0).expand(bsz, -1)

        noise_input_ids = torch.full_like(input_ids, self.mask_token_id)
        noise_input_ids[is_block_start] = input_ids[is_block_start]
        return noise_input_ids

    def _create_position_ids(self, anchor_positions: torch.Tensor) -> torch.Tensor:
        """Create absolute position IDs for parallel draft blocks."""
        bsz, n_blocks = anchor_positions.shape
        device = anchor_positions.device
        offsets = torch.arange(self.block_size, device=device).view(1, 1, -1)
        pos_ids = anchor_positions.unsqueeze(-1) + offsets
        return pos_ids.view(bsz, -1)

    def _create_noise_embed(self, input_ids, anchor_positions, block_keep_mask):
        bsz, seq_len = input_ids.shape
        n = anchor_positions.shape[1]
        bs = self.block_size
        device = input_ids.device

        noise_ids = torch.full(
            (bsz, n * bs), self.mask_token_id, dtype=torch.long, device=device
        )

        block_starts = torch.arange(n, device=device) * bs
        block_starts = block_starts.unsqueeze(0).expand(bsz, -1)

        valid_anchor_positions = anchor_positions.clamp(0, seq_len - 1)
        anchor_tokens = torch.gather(input_ids, 1, valid_anchor_positions)

        flat_batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, n)
        noise_ids[flat_batch_idx, block_starts] = torch.where(
            block_keep_mask,
            anchor_tokens,
            torch.tensor(self.mask_token_id, dtype=torch.long, device=device),
        )

        return self.embed_tokens(noise_ids)

    def _dpace_weight(
        self,
        prob: torch.Tensor,
        binary_mask: torch.Tensor,
        binary_mask_b: torch.Tensor,
        loss_type: str,
    ) -> torch.Tensor:
        """Compute detached D-PACE position weights.

        ``prob`` is the draft probability on the target token at each draft
        position. Invalid positions are treated as multiplicative no-ops inside
        prefix products and excluded from suffix sums; the caller still
        multiplies the returned weights by ``binary_mask`` before reduction.
        """
        smooth = (1.0 - self.dpace_alpha) * prob + self.dpace_alpha
        smooth = torch.where(binary_mask_b, smooth, torch.ones_like(smooth))
        prefix = torch.cumprod(smooth, dim=-1)

        if loss_type == "dpace-cumulative-confidence-only":
            return prefix

        suffix = torch.flip(
            torch.cumsum(torch.flip(prefix * binary_mask, dims=[-1]), dim=-1),
            dims=[-1],
        )

        if loss_type == "dpace":
            return suffix
        if loss_type == "dpace-continuation-value-only":
            return suffix / prefix.clamp_min(torch.finfo(prefix.dtype).tiny)
        raise ValueError(f"unknown D-PACE loss_type {loss_type!r}")

    def _compute_l1_losses(
        self,
        student_logits_by_pass: Dict[str, torch.Tensor],
        weights_by_pass: Dict[str, torch.Tensor],
        teacher_hidden: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute exact full probability L1 in selected-token chunks.

        Teacher probabilities are shared across P1 and P2 so the frozen target
        LM head is evaluated only once per selected token.
        """
        if student_logits_by_pass.keys() != weights_by_pass.keys():
            raise ValueError("student-logit and L1-weight pass sets must match")
        if not student_logits_by_pass:
            return {}

        flat_teacher_hidden = teacher_hidden.reshape(-1, teacher_hidden.size(-1))
        flat_students = {
            name: logits.reshape(-1, logits.size(-1))
            for name, logits in student_logits_by_pass.items()
        }
        flat_weights = {
            name: weights.reshape(-1).float()
            for name, weights in weights_by_pass.items()
        }

        num_positions = flat_teacher_hidden.size(0)
        if any(student.size(0) != num_positions for student in flat_students.values()):
            raise ValueError("teacher and student sampled-position counts do not match")
        if any(weight.numel() != num_positions for weight in flat_weights.values()):
            raise ValueError(
                "teacher and L1-weight sampled-position counts do not match"
            )

        union_selected = torch.zeros(
            num_positions, dtype=torch.bool, device=flat_teacher_hidden.device
        )
        for weight in flat_weights.values():
            union_selected |= weight > 0
        selected_indices = union_selected.nonzero(as_tuple=False).flatten()

        numerators = {
            name: flat_teacher_hidden.new_zeros((), dtype=torch.float32)
            for name in flat_students
        }
        denominators = {
            name: weight.sum().clamp_min(1e-6) for name, weight in flat_weights.items()
        }
        if selected_indices.numel() == 0:
            return {
                name: student.float().sum() * 0.0
                for name, student in flat_students.items()
            }

        for start in range(0, selected_indices.numel(), self.l1_token_chunk_size):
            indices = selected_indices[start : start + self.l1_token_chunk_size]
            with torch.no_grad():
                teacher_logits = self.lm_head(flat_teacher_hidden[indices])
                teacher_prob = F.softmax(teacher_logits.float(), dim=-1)

            for name, student in flat_students.items():
                student_prob = F.softmax(student[indices].float(), dim=-1)
                token_l1 = (student_prob - teacher_prob).abs().sum(dim=-1)
                numerators[name] = (
                    numerators[name] + (token_l1 * flat_weights[name][indices]).sum()
                )

        return {name: numerators[name] / denominators[name] for name in flat_students}

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        teacher_last_hidden_states: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Parallel block-wise training forward pass."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        anchor_positions, block_keep_mask = self._sample_anchor_positions(
            seq_len, loss_mask, device
        )

        noise_embedding = self._create_noise_embed(
            input_ids, anchor_positions, block_keep_mask
        )

        context_position_ids = (
            torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        )
        draft_position_ids = self._create_position_ids(anchor_positions)
        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

        mask_builder = (
            create_dflash_block_mask
            if self.attention_backend == "flex_attention"
            else create_dflash_sdpa_mask
        )
        mask_kwargs = {
            "anchor_positions": anchor_positions,
            "block_keep_mask": block_keep_mask,
            "S": seq_len,
            "block_size": self.block_size,
            "device": device,
        }
        pass1_attn_mask = mask_builder(
            **mask_kwargs,
            intra_block_mode=self.pass1_attention_mode,
        )
        if self.pass2_attention_mode == self.pass1_attention_mode:
            pass2_attn_mask = pass1_attn_mask
        else:
            pass2_attn_mask = mask_builder(
                **mask_kwargs,
                intra_block_mode=self.pass2_attention_mode,
            )

        output_hidden = self.draft_model(
            position_ids=full_position_ids,
            noise_embedding=noise_embedding,
            target_hidden=hidden_states,
            attention_mask=pass1_attn_mask,
        )

        logits = self.lm_head(output_hidden)

        # --- Labels: same-position prediction (position k predicts token anchor+k) ---
        label_offsets = torch.arange(0, self.block_size, device=device).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        valid_label_mask = label_indices < seq_len
        safe_label_indices = label_indices.clamp(max=seq_len - 1)

        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_label_indices,
        )

        # --- Weight mask: block validity * bounds * exclude anchor (pos 0) * loss_mask ---
        weight_mask = (
            block_keep_mask.unsqueeze(-1).expand(-1, -1, self.block_size).float()
        )
        weight_mask = weight_mask * valid_label_mask.float()

        pos_in_block = torch.arange(self.block_size, device=device).view(1, 1, -1)
        weight_mask = weight_mask * (pos_in_block > 0).float()

        original_loss_mask_gathered = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
            2,
            safe_label_indices,
        )
        weight_mask = weight_mask * original_loss_mask_gathered

        binary_eval_mask = weight_mask.view(-1)

        # --- Cross entropy ---
        flat_logits = logits.view(-1, logits.size(-1))
        flat_targets = target_ids.view(-1)

        loss_per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")

        # GT-guided OPUT uses pass-1 confidence to choose the pass-2 canvas and,
        # independently, which positions each pass supervises.
        high_conf = None
        true_overwrite = None
        pass1_maxprob_flat = None
        pred_ids_pass1 = None
        if self.oput and self.training:
            with torch.no_grad():
                if self.oput_mode == "gt_guided":
                    pass1_maxprob, pred_ids_pass1 = torch.softmax(logits, dim=-1).max(
                        dim=-1
                    )
                    pass1_maxprob_flat = pass1_maxprob.view(bsz, -1)
                    high_conf = pass1_maxprob_flat > self.oput_conf_threshold
                    true_overwrite = high_conf & (
                        pred_ids_pass1.view(bsz, -1) != flat_targets.view(bsz, -1)
                    )
                else:
                    pred_ids_pass1 = torch.argmax(logits, dim=-1)

        if self.loss_type == "dflash":
            # Preserve the existing DFlash weighted-mean behavior.
            loss_weights = weight_mask
            if high_conf is not None and self.oput_pass1_loss == "high":
                n_blocks_ = anchor_positions.shape[1]
                loss_weights = loss_weights * high_conf.float().view(
                    bsz, n_blocks_, self.block_size
                )
            if self.loss_decay_gamma is not None and self.loss_decay_gamma > 0:
                k = torch.arange(self.block_size, device=device).view(1, 1, -1)
                decay_weights = torch.exp(
                    -(k - 1).clamp(min=0).float() / self.loss_decay_gamma
                )
                loss_weights = loss_weights * decay_weights

            flat_weights = loss_weights.view(-1)
            valid_token_count = flat_weights.sum() + 1e-6
            pass1_ce_loss = (loss_per_token * flat_weights).sum() / valid_token_count
        elif self.loss_type in _DPACE_LOSS_TYPES:
            neg_log_q = loss_per_token.view_as(target_ids)
            with torch.no_grad():
                q = torch.exp(-neg_log_q)
                dpace_weights = self._dpace_weight(
                    q,
                    weight_mask,
                    weight_mask > 0,
                    self.loss_type,
                )
            loss_weights = weight_mask * dpace_weights
            pass1_ce_loss = (neg_log_q * loss_weights).sum() / float(bsz)
        else:
            raise ValueError(f"unknown loss_type {self.loss_type!r}")

        pass2_ce_loss = pass1_ce_loss.new_zeros(())
        edit_logits = None
        edit_loss_weights = None

        # --- OPUT (On-Policy Unmasking Training): second pass ---
        # Fill mask positions with pass-1 argmax predictions, forward again,
        # supervise all non-anchor positions. Teaches model to correct its own errors.
        if self.oput and self.training:
            with torch.no_grad():
                if pred_ids_pass1 is None:
                    pred_ids_pass1 = torch.argmax(logits, dim=-1)

                n_blocks = anchor_positions.shape[1]
                bs = self.block_size
                flat_preds = pred_ids_pass1.view(bsz, n_blocks * bs)

                if self.oput_mode == "standard":
                    # Standard OPUT: pass-2 input = all pass-1 predictions
                    edit_noise_ids = flat_preds.clone()
                elif self.oput_mode == "gt_guided":
                    # GT-Guided curriculum: high-conf positions (supervised in
                    # pass-1) become GT context; the rest — supervised only in
                    # pass-2 — filled per oput_pass2_fill:
                    #   mask:  all remaining positions stay MASK
                    #   token: all remaining positions carry the pass-1 prediction
                    #   mixed: mid-conf (>mixed threshold) carry pass-1 preds,
                    #          lowest-conf stay MASK
                    flat_high_conf = high_conf.view(bsz, n_blocks * bs)
                    gt_tokens = flat_targets.view(bsz, n_blocks * bs)
                    all_mask = torch.full_like(flat_preds, self.mask_token_id)
                    if self.oput_pass2_fill == "token":
                        low_conf_fill = flat_preds
                    elif self.oput_pass2_fill == "mixed":
                        mid_conf = (
                            pass1_maxprob_flat.view(bsz, n_blocks * bs)
                            > self.oput_mixed_threshold
                        )
                        low_conf_fill = torch.where(mid_conf, flat_preds, all_mask)
                    else:  # "mask"
                        low_conf_fill = all_mask
                    edit_noise_ids = torch.where(
                        flat_high_conf, gt_tokens, low_conf_fill
                    )
                else:
                    edit_noise_ids = flat_preds.clone()

                # Overwrite anchor positions (block starts) with real tokens
                block_starts = torch.arange(n_blocks, device=device) * bs
                valid_anchors = anchor_positions.clamp(0, seq_len - 1)
                anchor_tokens = torch.gather(input_ids, 1, valid_anchors)
                anchor_tokens = torch.where(
                    block_keep_mask,
                    anchor_tokens,
                    torch.full_like(anchor_tokens, self.mask_token_id),
                )
                batch_idx = (
                    torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, n_blocks)
                )
                edit_noise_ids[batch_idx, block_starts.unsqueeze(0).expand(bsz, -1)] = (
                    anchor_tokens
                )

            edit_noise_embedding = self.embed_tokens(edit_noise_ids)

            edit_output_hidden = self.draft_model(
                position_ids=full_position_ids,
                noise_embedding=edit_noise_embedding,
                target_hidden=hidden_states,
                attention_mask=pass2_attn_mask,
            )

            edit_logits = self.lm_head(edit_output_hidden)

            # Loss computation
            edit_flat_logits = edit_logits.view(-1, edit_logits.size(-1))
            edit_loss_per_token = F.cross_entropy(
                edit_flat_logits, flat_targets, reduction="none"
            )

            if self.loss_type == "dflash":
                edit_loss_weights = weight_mask.clone()

                if self.oput_mode == "gt_guided" and self.oput_pass2_loss == "low":
                    selective_mask = (~high_conf).float().view(bsz, n_blocks, bs)
                    edit_loss_weights = edit_loss_weights * selective_mask

                if self.loss_decay_gamma is not None and self.loss_decay_gamma > 0:
                    k = torch.arange(self.block_size, device=device).view(1, 1, -1)
                    decay_weights = torch.exp(
                        -(k - 1).clamp(min=0).float() / self.loss_decay_gamma
                    )
                    edit_loss_weights = edit_loss_weights * decay_weights
                edit_flat_weights = edit_loss_weights.view(-1)
                edit_valid_count = edit_flat_weights.sum() + 1e-6
                pass2_ce_loss = (
                    edit_loss_per_token * edit_flat_weights
                ).sum() / edit_valid_count
            else:
                edit_neg_log_q = edit_loss_per_token.view_as(target_ids)
                with torch.no_grad():
                    eq = torch.exp(-edit_neg_log_q)
                    edit_dpace_weights = self._dpace_weight(
                        eq,
                        weight_mask,
                        weight_mask > 0,
                        self.loss_type,
                    )
                edit_loss_w = weight_mask * edit_dpace_weights
                if self.oput_mode == "gt_guided" and self.oput_pass2_loss == "low":
                    selective_mask = (~high_conf).float().view_as(target_ids)
                    edit_loss_w = edit_loss_w * selective_mask
                edit_loss_weights = edit_loss_w
                pass2_ce_loss = (edit_neg_log_q * edit_loss_w).sum() / float(bsz)

        ce_loss = pass1_ce_loss + pass2_ce_loss

        valid_token_mask = weight_mask > 0
        high_conf_token_mask = (
            valid_token_mask & high_conf.view_as(valid_token_mask)
            if high_conf is not None
            else torch.zeros_like(valid_token_mask, dtype=torch.bool)
        )
        overwrite_token_mask = (
            valid_token_mask & true_overwrite.view_as(valid_token_mask)
            if true_overwrite is not None
            else torch.zeros_like(valid_token_mask, dtype=torch.bool)
        )
        l1_token_mask = build_l1_token_mask(
            self.l1_scope,
            valid_token_mask,
            high_conf_token_mask if high_conf is not None else None,
            overwrite_token_mask if true_overwrite is not None else None,
        )

        zero_loss = pass1_ce_loss.float() * 0.0
        pass1_l1_loss = zero_loss
        pass2_l1_loss = zero_loss
        if self.l1_alpha > 0:
            if teacher_last_hidden_states is None:
                raise ValueError(
                    "teacher_last_hidden_states is required when l1_alpha > 0"
                )

            teacher_hidden = gather_causal_teacher_hidden(
                teacher_last_hidden_states,
                safe_label_indices,
            )
            student_logits_by_pass = {}
            weights_by_pass = {}
            if self.l1_pass in {"pass1", "both"}:
                student_logits_by_pass["pass1"] = logits
                weights_by_pass["pass1"] = loss_weights * l1_token_mask.to(
                    loss_weights.dtype
                )
            if self.l1_pass in {"pass2", "both"}:
                if edit_logits is None or edit_loss_weights is None:
                    raise ValueError(
                        "pass-2 probability L1 requested but no OPUT pass was produced"
                    )
                student_logits_by_pass["pass2"] = edit_logits
                weights_by_pass["pass2"] = edit_loss_weights * l1_token_mask.to(
                    edit_loss_weights.dtype
                )

            l1_losses = self._compute_l1_losses(
                student_logits_by_pass,
                weights_by_pass,
                teacher_hidden,
            )
            pass1_l1_loss = l1_losses.get("pass1", zero_loss)
            pass2_l1_loss = l1_losses.get("pass2", zero_loss)

        l1_loss = pass1_l1_loss + pass2_l1_loss
        loss = combine_ce_and_l1(
            ce_loss,
            l1_loss,
            self.ce_alpha,
            self.l1_alpha,
        )

        # --- Accuracy ---
        with torch.no_grad():
            pred_ids = (
                pred_ids_pass1.view(-1)
                if pred_ids_pass1 is not None
                else torch.argmax(flat_logits, dim=-1)
            )
            correct = (pred_ids == flat_targets) & (binary_eval_mask > 0.5)
            actual_token_count = binary_eval_mask.sum() + 1e-6
            accuracy = correct.sum().float() / actual_token_count

        metrics = {
            "ce_loss": ce_loss.detach(),
            "l1_loss": l1_loss.detach(),
            "pass1_ce_loss": pass1_ce_loss.detach(),
            "pass2_ce_loss": pass2_ce_loss.detach(),
            "pass1_l1_loss": pass1_l1_loss.detach(),
            "pass2_l1_loss": pass2_l1_loss.detach(),
            "valid_tokens": valid_token_mask.sum().detach().float(),
            "l1_selected_tokens": l1_token_mask.sum().detach().float(),
            "high_conf_tokens": high_conf_token_mask.sum().detach().float(),
            "overwrite_tokens": overwrite_token_mask.sum().detach().float(),
        }
        return loss, accuracy, metrics
