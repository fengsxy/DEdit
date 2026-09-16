#!/usr/bin/env python3
"""Fixed-weight future-visibility counterfactuals for DEdit W32 P3."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import distributed as torch_dist
from torch import nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
)

from trace_utils import (
    append_jsonl_durable,
    atomic_write_json,
    compare_token_sequences,
    load_baseline_rows,
    load_jsonl_and_repair_tail,
    select_aligned_baseline,
    sha256_file,
    token_sha256,
)
from visibility import build_edit_attention_mask


TRAJECTORY = "dedit_w32_p3_native31"
COMMON_PROPOSALS = 16
DEDIT_PROPOSALS = 31
ARM_ORDER = (
    "dedit_p1_common16",
    "domino_causal_common16",
    "dedit_p2_common16",
    "dedit_p2_explicit_bidir_common16",
    "dedit_p2_causal_common16",
    "dedit_p3_common16",
    "dedit_p3_explicit_bidir_recursive_common16",
    "dedit_p3_causal_recursive_common16",
)

def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_file(path: str | Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"hash mismatch for {path}: {actual} != {expected}")
    return actual


def build_domino_class(public_model):
    class DominoDraftModel(public_model.DFlashDraftModel):
        def __init__(self, config) -> None:
            super().__init__(config)
            dflash_config = config.dflash_config
            self.projector_type = dflash_config.get("projector_type")
            self.pure_draft_prefix_len = dflash_config.get(
                "pure_draft_prefix_len", 0
            )
            self.emb_dim = dflash_config["emb_dim"]
            self.gru_hidden_dim = dflash_config["gru_hidden_dim"]
            if self.projector_type != "domino":
                raise ValueError(
                    f"expected Domino projector, got {self.projector_type!r}"
                )
            self.prefix_gru = nn.GRU(
                input_size=config.hidden_size,
                hidden_size=self.gru_hidden_dim,
                num_layers=1,
                batch_first=True,
                bias=False,
            )
            self.embed_proj = nn.Sequential(
                nn.Linear(
                    config.hidden_size + self.gru_hidden_dim,
                    self.emb_dim,
                    bias=False,
                ),
                nn.SiLU(),
                nn.Linear(
                    self.emb_dim,
                    config.vocab_size,
                    bias=False,
                ),
            )
            self.post_init()

    return DominoDraftModel


def load_draft_exact(
    public_model,
    checkpoint: Path,
    family: str,
    expected_layers: int,
    expected_parameters: int,
    device,
    attention_backend: str,
):
    draft_config = AutoConfig.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        local_files_only=True,
    )
    if family == "domino":
        draft = build_domino_class(public_model)(draft_config)
    elif family == "dedit":
        draft = public_model.DFlashDraftModel(draft_config)
    else:
        raise ValueError(f"unsupported draft family: {family}")

    weights = sorted(checkpoint.glob("model*.safetensors"))
    if len(weights) != 1:
        raise RuntimeError(
            f"{checkpoint}: expected one safetensors file, got {weights}"
        )
    state_dict = load_file(str(weights[0]), device="cpu")
    draft.load_state_dict(state_dict, strict=True)
    del state_dict
    draft.config._attn_implementation = attention_backend
    draft = draft.to(device=device, dtype=torch.bfloat16).eval()

    parameter_count = sum(
        parameter.numel() for parameter in draft.parameters()
    )
    if parameter_count != expected_parameters:
        raise RuntimeError(
            f"{checkpoint}: parameter count {parameter_count} != "
            f"{expected_parameters}"
        )
    if int(draft.config.num_hidden_layers) != expected_layers:
        raise RuntimeError(
            f"{checkpoint}: layer count "
            f"{draft.config.num_hidden_layers} != {expected_layers}"
        )
    return draft, parameter_count


def load_exact_models(config: dict[str, Any], device):
    runner_root = Path(config["official_runner_root"])
    verify_file(
        runner_root / "official_aligned_eval.py",
        config["official_runner_sha256"],
    )
    sys.path.insert(0, str(runner_root))
    import official_aligned_eval as runner

    benchmark, public_model, pin = runner.import_pinned_dflash(
        Path(config["pinned_dflash_repo"])
    )
    if pin["commit"] != config["pinned_dflash_commit"]:
        raise RuntimeError(
            f"pinned DFlash drift: {pin['commit']} != "
            f"{config['pinned_dflash_commit']}"
        )
    attention_backend = benchmark._get_transformers_attn_impl()
    if attention_backend != "sdpa":
        raise RuntimeError(
            f"attention backend drifted to {attention_backend}"
        )

    for prefix in ("domino", "dedit"):
        checkpoint = Path(config[f"{prefix}_checkpoint"])
        verify_file(
            checkpoint / "model.safetensors",
            config[f"{prefix}_model_sha256"],
        )
        verify_file(
            checkpoint / "config.json",
            config[f"{prefix}_config_sha256"],
        )
        verify_file(
            checkpoint / "dflash.py",
            config[f"{prefix}_code_sha256"],
        )

    target = AutoModelForCausalLM.from_pretrained(
        config["target_model"],
        attn_implementation=attention_backend,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        config["target_model"], local_files_only=True
    )
    domino, domino_parameters = load_draft_exact(
        public_model,
        Path(config["domino_checkpoint"]),
        "domino",
        5,
        int(config["expected_parameters"]["domino"]),
        device,
        attention_backend,
    )
    dedit, dedit_parameters = load_draft_exact(
        public_model,
        Path(config["dedit_checkpoint"]),
        "dedit",
        5,
        int(config["expected_parameters"]["dedit"]),
        device,
        attention_backend,
    )
    if int(domino.block_size) != 16:
        raise RuntimeError("Domino-800K must use block size 16")
    if int(dedit.block_size) != 32:
        raise RuntimeError("DEdit W32 must use block size 32")
    if list(domino.target_layer_ids) != list(dedit.target_layer_ids):
        raise RuntimeError("Domino and DEdit target layers differ")

    metadata = {
        "pin": pin,
        "attention_backend": attention_backend,
        "parameter_counts": {
            "domino": domino_parameters,
            "dedit": dedit_parameters,
        },
        "target_layer_ids": [
            int(value) for value in domino.target_layer_ids
        ],
        "domino_block_size": int(domino.block_size),
        "dedit_block_size": int(dedit.block_size),
        "common_proposals": COMMON_PROPOSALS,
        "trajectory": TRAJECTORY,
    }
    return (
        target,
        tokenizer,
        domino,
        dedit,
        public_model.extract_context_feature,
        metadata,
    )


def normalize_token_ids(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [int(value)]
    return [int(token_id) for token_id in value]


def decode_ids(tokenizer, token_ids: list[int]) -> str:
    return tokenizer.decode(
        [int(token_id) for token_id in token_ids],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def logit_profile(
    logits: torch.Tensor,
    selected_ids: torch.Tensor,
) -> dict[str, list[float]]:
    float_logits = logits.float()
    values = torch.topk(float_logits, k=2, dim=-1).values
    probabilities = torch.softmax(float_logits, dim=-1)
    selected_probability = probabilities.gather(
        dim=-1, index=selected_ids.unsqueeze(-1)
    ).squeeze(-1)
    return {
        "selected_probability": [
            float(value) for value in selected_probability[0].tolist()
        ],
        "top1_probability": [
            float(value)
            for value in probabilities.amax(dim=-1)[0].tolist()
        ],
        "top1_top2_margin": [
            float(value)
            for value in (values[..., 0] - values[..., 1])[0].tolist()
        ],
    }


def accepted_proposals(
    candidate_ids: torch.Tensor,
    posterior: torch.Tensor,
) -> int:
    matches = candidate_ids[:, 1:] == posterior[:, :-1]
    return int(matches.cumprod(dim=1).sum(dim=1)[0].item())


def first_stop_position(
    token_ids: torch.Tensor,
    stop_token_ids: list[int],
) -> int | None:
    stop_mask = torch.zeros_like(token_ids, dtype=torch.bool)
    for token_id in stop_token_ids:
        stop_mask |= token_ids == int(token_id)
    positions = stop_mask.nonzero(as_tuple=True)[0]
    return None if positions.numel() == 0 else int(positions[0].item())


def dedit_candidates_rich(
    dedit,
    target,
    target_hidden,
    output_ids,
    position_ids,
    start: int,
    cache,
    validate_mask_control: bool,
) -> dict[str, Any]:
    block_size = int(dedit.block_size)
    block = output_ids[:, start : start + block_size].clone()
    cache_before = cache.get_seq_length()
    span = position_ids[:, cache_before : start + block_size]
    mask_kwargs = {
        "cached_context": int(cache_before),
        "fresh_context": int(target_hidden.shape[1]),
        "block_size": block_size,
        "device": block.device,
    }

    hidden_1 = dedit(
        target_hidden=target_hidden,
        noise_embedding=target.model.embed_tokens(block),
        position_ids=span,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    logits_1 = target.lm_head(hidden_1[:, 1 - block_size :, :])
    predictions_1 = torch.argmax(logits_1, dim=-1)
    profile_1 = logit_profile(logits_1, predictions_1)
    cache.crop(cache_before)

    block_2 = block.clone()
    block_2[:, 1:] = predictions_1
    hidden_2 = dedit(
        target_hidden=target_hidden,
        noise_embedding=target.model.embed_tokens(block_2),
        position_ids=span,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    logits_2 = target.lm_head(hidden_2[:, 1 - block_size :, :])
    predictions_2 = torch.argmax(logits_2, dim=-1)
    profile_2 = logit_profile(logits_2, predictions_2)
    cache.crop(cache_before)

    bidirectional_mask = build_edit_attention_mask(
        **mask_kwargs,
        mode="bidirectional",
    )
    hidden_2_explicit_bidir = dedit(
        target_hidden=target_hidden,
        noise_embedding=target.model.embed_tokens(block_2),
        position_ids=span,
        attention_mask=bidirectional_mask,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    logits_2_explicit_bidir = target.lm_head(
        hidden_2_explicit_bidir[:, 1 - block_size :, :]
    )
    predictions_2_explicit_bidir = torch.argmax(
        logits_2_explicit_bidir,
        dim=-1,
    )
    profile_2_explicit_bidir = logit_profile(
        logits_2_explicit_bidir,
        predictions_2_explicit_bidir,
    )
    cache.crop(cache_before)

    causal_mask = build_edit_attention_mask(
        **mask_kwargs,
        mode="causal",
    )
    hidden_2_causal = dedit(
        target_hidden=target_hidden,
        noise_embedding=target.model.embed_tokens(block_2),
        position_ids=span,
        attention_mask=causal_mask,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    logits_2_causal = target.lm_head(
        hidden_2_causal[:, 1 - block_size :, :]
    )
    predictions_2_causal = torch.argmax(logits_2_causal, dim=-1)
    profile_2_causal = logit_profile(
        logits_2_causal,
        predictions_2_causal,
    )
    cache.crop(cache_before)

    block_3_explicit_bidir = block.clone()
    block_3_explicit_bidir[:, 1:] = predictions_2_explicit_bidir
    hidden_3_explicit_bidir = dedit(
        target_hidden=target_hidden,
        noise_embedding=target.model.embed_tokens(
            block_3_explicit_bidir
        ),
        position_ids=span,
        attention_mask=bidirectional_mask,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    logits_3_explicit_bidir = target.lm_head(
        hidden_3_explicit_bidir[:, 1 - block_size :, :]
    )
    predictions_3_explicit_bidir = torch.argmax(
        logits_3_explicit_bidir,
        dim=-1,
    )
    profile_3_explicit_bidir = logit_profile(
        logits_3_explicit_bidir,
        predictions_3_explicit_bidir,
    )
    cache.crop(cache_before)

    block_3_causal = block.clone()
    block_3_causal[:, 1:] = predictions_2_causal
    hidden_3_causal = dedit(
        target_hidden=target_hidden,
        noise_embedding=target.model.embed_tokens(block_3_causal),
        position_ids=span,
        attention_mask=causal_mask,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    logits_3_causal = target.lm_head(
        hidden_3_causal[:, 1 - block_size :, :]
    )
    predictions_3_causal = torch.argmax(logits_3_causal, dim=-1)
    profile_3_causal = logit_profile(
        logits_3_causal,
        predictions_3_causal,
    )
    cache.crop(cache_before)

    block_3 = block.clone()
    block_3[:, 1:] = predictions_2
    hidden_3 = dedit(
        target_hidden=target_hidden,
        noise_embedding=target.model.embed_tokens(block_3),
        position_ids=span,
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    logits_3 = target.lm_head(hidden_3[:, 1 - block_size :, :])
    predictions_3 = torch.argmax(logits_3, dim=-1)
    profile_3 = logit_profile(logits_3, predictions_3)
    cache.crop(start)

    mask_control = {
        "diagnostics_requested": bool(validate_mask_control),
        "p2_native_vs_explicit_bidir_top1_equal": bool(
            torch.equal(predictions_2, predictions_2_explicit_bidir)
        ),
        "p2_native_vs_explicit_bidir_max_abs_logit_delta": float(
            (logits_2.float() - logits_2_explicit_bidir.float())
            .abs()
            .amax()
            .item()
        ),
        "p3_native_vs_explicit_bidir_top1_equal": bool(
            torch.equal(predictions_3, predictions_3_explicit_bidir)
        ),
        "p3_native_vs_explicit_bidir_max_abs_logit_delta": float(
            (logits_3.float() - logits_3_explicit_bidir.float())
            .abs()
            .amax()
            .item()
        ),
    }
    del (
        bidirectional_mask,
        causal_mask,
        hidden_1,
        hidden_2,
        hidden_2_explicit_bidir,
        hidden_2_causal,
        hidden_3,
        hidden_3_explicit_bidir,
        hidden_3_causal,
        logits_1,
        logits_2,
        logits_2_explicit_bidir,
        logits_2_causal,
        logits_3,
        logits_3_explicit_bidir,
        logits_3_causal,
    )
    return {
        "anchor": block[:, :1],
        "p1_ids": predictions_1,
        "p2_ids": predictions_2,
        "p2_explicit_bidir_ids": predictions_2_explicit_bidir,
        "p2_causal_ids": predictions_2_causal,
        "p3_ids": predictions_3,
        "p3_explicit_bidir_recursive_ids": (
            predictions_3_explicit_bidir
        ),
        "p3_causal_recursive_ids": predictions_3_causal,
        "p1_profile": profile_1,
        "p2_profile": profile_2,
        "p2_explicit_bidir_profile": profile_2_explicit_bidir,
        "p2_causal_profile": profile_2_causal,
        "p3_profile": profile_3,
        "p3_explicit_bidir_recursive_profile": (
            profile_3_explicit_bidir
        ),
        "p3_causal_recursive_profile": profile_3_causal,
        "mask_control": mask_control,
    }


def domino_correct_shared_rich(
    domino,
    target,
    target_hidden,
    output_ids,
    position_ids,
    start: int,
    cache,
    shared_proposal_ids: torch.Tensor,
) -> dict[str, Any]:
    if shared_proposal_ids.shape[1] != COMMON_PROPOSALS:
        raise ValueError("shared Domino proposal must contain 16 tokens")
    block_size = int(domino.block_size)
    block = output_ids[:, start : start + block_size].clone()
    parallel_hiddens = domino(
        target_hidden=target_hidden,
        noise_embedding=target.model.embed_tokens(block),
        position_ids=position_ids[
            :, cache.get_seq_length() : start + block_size
        ],
        past_key_values=cache,
        use_cache=True,
        is_causal=False,
    )
    cache.crop(start)
    parallel_hiddens = parallel_hiddens[:, -block_size:, :]
    base_logits = target.lm_head(parallel_hiddens)

    first = shared_proposal_ids[:, :1]
    realized = torch.cat([block[:, :1], first], dim=1)
    _, gru_hidden = domino.prefix_gru(target.model.embed_tokens(realized))
    causal_ids = [first]
    causal_logits = [base_logits[:, :1, :]]
    for index in range(1, block_size):
        state = gru_hidden.transpose(0, 1)
        bias = domino.embed_proj(
            torch.cat(
                [parallel_hiddens[:, index : index + 1, :], state],
                dim=-1,
            )
        )
        current_logits = base_logits[:, index : index + 1, :] + bias
        current = torch.argmax(current_logits, dim=-1)
        causal_logits.append(current_logits)
        causal_ids.append(current)
        if index + 1 < block_size:
            _, gru_hidden = domino.prefix_gru(
                target.model.embed_tokens(current), gru_hidden
            )

    causal_ids_tensor = torch.cat(causal_ids, dim=1)
    causal_logits_tensor = torch.cat(causal_logits, dim=1)
    profile = logit_profile(causal_logits_tensor, causal_ids_tensor)
    del base_logits, causal_logits_tensor, parallel_hiddens
    return {
        "ids": causal_ids_tensor,
        "profile": profile,
        "shared_first_token_fixed": True,
    }


def verify_shadow(
    target,
    target_cache,
    candidate,
    position_ids,
    start: int,
) -> dict[str, Any]:
    verified = target(
        candidate,
        position_ids=position_ids[:, start : start + candidate.shape[1]],
        past_key_values=target_cache,
        use_cache=True,
    )
    posterior = torch.argmax(verified.logits, dim=-1)
    result = {
        "accepted": accepted_proposals(candidate, posterior),
        "posterior": posterior,
    }
    target_cache.crop(start)
    del verified
    return result


def proposal_payload(
    tokenizer,
    proposal_ids: torch.Tensor,
    profile: dict[str, list[float]],
) -> dict[str, Any]:
    ids = [int(token_id) for token_id in proposal_ids[0].tolist()]
    return {
        "proposal_ids": ids,
        "proposal_text": decode_ids(tokenizer, ids),
        **profile,
    }


def arm_payload(
    tokenizer,
    proposal_ids: torch.Tensor,
    profile: dict[str, list[float]],
    verification: dict[str, Any],
    accepted_override: int | None = None,
) -> dict[str, Any]:
    ids = [int(token_id) for token_id in proposal_ids[0].tolist()]
    posterior_ids = [
        int(token_id)
        for token_id in verification["posterior"][0, :-1].tolist()
    ][: len(ids)]
    accepted = (
        int(verification["accepted"])
        if accepted_override is None
        else int(accepted_override)
    )
    return {
        "accepted_proposals": accepted,
        "natural_tau": accepted + 1,
        "proposal_ids": ids,
        "proposal_text": decode_ids(tokenizer, ids),
        "target_posterior_ids": posterior_ids,
        **profile,
    }


def comparison_payload(
    source: dict[str, Any],
    output: dict[str, Any],
) -> dict[str, Any]:
    return compare_token_sequences(
        source["proposal_ids"],
        output["proposal_ids"],
        source["target_posterior_ids"],
        int(source["accepted_proposals"]),
        int(output["accepted_proposals"]),
    )


@torch.inference_mode()
def measure_response(
    extract_context_feature,
    target,
    tokenizer,
    domino,
    dedit,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    stop_token_ids: list[int],
    validate_mask_control: bool,
) -> dict[str, Any]:
    device = next(target.parameters()).device
    input_ids = input_ids.to(device)
    input_length = int(input_ids.shape[1])
    max_length = input_length + max_new_tokens
    block_size = int(dedit.block_size)
    output_ids = torch.full(
        (1, max_length + block_size + 1),
        int(dedit.mask_token_id),
        dtype=torch.long,
        device=device,
    )
    position_ids = torch.arange(
        output_ids.shape[1], device=device
    ).unsqueeze(0)
    target_cache = DynamicCache()
    domino_cache = DynamicCache()
    dedit_cache = DynamicCache()

    prefill = target(
        input_ids,
        position_ids=position_ids[:, :input_length],
        past_key_values=target_cache,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )
    output_ids[:, :input_length] = input_ids
    output_ids[:, input_length] = torch.argmax(
        prefill.logits[:, -1:, :], dim=-1
    ).squeeze()
    target_hidden = extract_context_feature(
        prefill.hidden_states, dedit.target_layer_ids
    )
    del prefill

    start = input_length
    events: list[dict[str, Any]] = []
    trajectory_lengths: list[int] = []
    while start < max_length:
        dedit_rows = dedit_candidates_rich(
            dedit,
            target,
            target_hidden,
            output_ids,
            position_ids,
            start,
            dedit_cache,
            validate_mask_control,
        )
        common_p1 = dedit_rows["p1_ids"][:, :COMMON_PROPOSALS]
        domino_rows = domino_correct_shared_rich(
            domino,
            target,
            target_hidden,
            output_ids,
            position_ids,
            start,
            domino_cache,
            common_p1,
        )

        anchor = dedit_rows["anchor"]
        candidates = {
            "dedit_p1_common16": torch.cat(
                [anchor, common_p1], dim=1
            ),
            "domino_causal_common16": torch.cat(
                [anchor, domino_rows["ids"]], dim=1
            ),
            "dedit_p2_common16": torch.cat(
                [
                    anchor,
                    dedit_rows["p2_ids"][:, :COMMON_PROPOSALS],
                ],
                dim=1,
            ),
            "dedit_p2_causal_common16": torch.cat(
                [
                    anchor,
                    dedit_rows["p2_causal_ids"][:, :COMMON_PROPOSALS],
                ],
                dim=1,
            ),
            "dedit_p2_explicit_bidir_common16": torch.cat(
                [
                    anchor,
                    dedit_rows["p2_explicit_bidir_ids"][
                        :, :COMMON_PROPOSALS
                    ],
                ],
                dim=1,
            ),
            "dedit_p3_native31": torch.cat(
                [anchor, dedit_rows["p3_ids"]], dim=1
            ),
            "dedit_p3_causal_recursive_common16": torch.cat(
                [
                    anchor,
                    dedit_rows["p3_causal_recursive_ids"][
                        :, :COMMON_PROPOSALS
                    ],
                ],
                dim=1,
            ),
            "dedit_p3_explicit_bidir_recursive_common16": torch.cat(
                [
                    anchor,
                    dedit_rows["p3_explicit_bidir_recursive_ids"][
                        :, :COMMON_PROPOSALS
                    ],
                ],
                dim=1,
            ),
        }
        profiles = {
            "dedit_p1_common16": {
                key: values[:COMMON_PROPOSALS]
                for key, values in dedit_rows["p1_profile"].items()
            },
            "domino_causal_common16": domino_rows["profile"],
            "dedit_p2_common16": {
                key: values[:COMMON_PROPOSALS]
                for key, values in dedit_rows["p2_profile"].items()
            },
            "dedit_p2_causal_common16": {
                key: values[:COMMON_PROPOSALS]
                for key, values in dedit_rows[
                    "p2_causal_profile"
                ].items()
            },
            "dedit_p2_explicit_bidir_common16": {
                key: values[:COMMON_PROPOSALS]
                for key, values in dedit_rows[
                    "p2_explicit_bidir_profile"
                ].items()
            },
            "dedit_p3_common16": {
                key: values[:COMMON_PROPOSALS]
                for key, values in dedit_rows["p3_profile"].items()
            },
            "dedit_p3_causal_recursive_common16": {
                key: values[:COMMON_PROPOSALS]
                for key, values in dedit_rows[
                    "p3_causal_recursive_profile"
                ].items()
            },
            "dedit_p3_explicit_bidir_recursive_common16": {
                key: values[:COMMON_PROPOSALS]
                for key, values in dedit_rows[
                    "p3_explicit_bidir_recursive_profile"
                ].items()
            },
        }

        verified = {
            arm: verify_shadow(
                target,
                target_cache,
                candidates[arm],
                position_ids,
                start,
            )
            for arm in (
                "dedit_p1_common16",
                "domino_causal_common16",
                "dedit_p2_common16",
                "dedit_p2_explicit_bidir_common16",
                "dedit_p2_causal_common16",
                "dedit_p3_explicit_bidir_recursive_common16",
                "dedit_p3_causal_recursive_common16",
            )
        }

        trajectory_candidate = candidates["dedit_p3_native31"]
        trajectory_output = target(
            trajectory_candidate,
            position_ids=position_ids[
                :, start : start + trajectory_candidate.shape[1]
            ],
            past_key_values=target_cache,
            use_cache=True,
            output_hidden_states=True,
        )
        trajectory_posterior = torch.argmax(
            trajectory_output.logits, dim=-1
        )
        trajectory_accepted = accepted_proposals(
            trajectory_candidate, trajectory_posterior
        )
        trajectory_verification = {
            "accepted": trajectory_accepted,
            "posterior": trajectory_posterior,
        }

        arms = {
            "dedit_p1_common16": arm_payload(
                tokenizer,
                common_p1,
                profiles["dedit_p1_common16"],
                verified["dedit_p1_common16"],
            ),
            "domino_causal_common16": arm_payload(
                tokenizer,
                domino_rows["ids"],
                profiles["domino_causal_common16"],
                verified["domino_causal_common16"],
            ),
            "dedit_p2_common16": arm_payload(
                tokenizer,
                dedit_rows["p2_ids"][:, :COMMON_PROPOSALS],
                profiles["dedit_p2_common16"],
                verified["dedit_p2_common16"],
            ),
            "dedit_p2_causal_common16": arm_payload(
                tokenizer,
                dedit_rows["p2_causal_ids"][:, :COMMON_PROPOSALS],
                profiles["dedit_p2_causal_common16"],
                verified["dedit_p2_causal_common16"],
            ),
            "dedit_p2_explicit_bidir_common16": arm_payload(
                tokenizer,
                dedit_rows["p2_explicit_bidir_ids"][
                    :, :COMMON_PROPOSALS
                ],
                profiles["dedit_p2_explicit_bidir_common16"],
                verified["dedit_p2_explicit_bidir_common16"],
            ),
            "dedit_p3_common16": arm_payload(
                tokenizer,
                dedit_rows["p3_ids"][:, :COMMON_PROPOSALS],
                profiles["dedit_p3_common16"],
                trajectory_verification,
                accepted_override=min(
                    trajectory_accepted, COMMON_PROPOSALS
                ),
            ),
            "dedit_p3_causal_recursive_common16": arm_payload(
                tokenizer,
                dedit_rows["p3_causal_recursive_ids"][
                    :, :COMMON_PROPOSALS
                ],
                profiles["dedit_p3_causal_recursive_common16"],
                verified["dedit_p3_causal_recursive_common16"],
            ),
            "dedit_p3_explicit_bidir_recursive_common16": arm_payload(
                tokenizer,
                dedit_rows["p3_explicit_bidir_recursive_ids"][
                    :, :COMMON_PROPOSALS
                ],
                profiles[
                    "dedit_p3_explicit_bidir_recursive_common16"
                ],
                verified[
                    "dedit_p3_explicit_bidir_recursive_common16"
                ],
            ),
        }
        intermediate = {
            "dedit_p1_full31": proposal_payload(
                tokenizer,
                dedit_rows["p1_ids"],
                dedit_rows["p1_profile"],
            ),
            "dedit_p2_full31": proposal_payload(
                tokenizer,
                dedit_rows["p2_ids"],
                dedit_rows["p2_profile"],
            ),
            "dedit_p2_causal_full31": proposal_payload(
                tokenizer,
                dedit_rows["p2_causal_ids"],
                dedit_rows["p2_causal_profile"],
            ),
            "dedit_p2_explicit_bidir_full31": proposal_payload(
                tokenizer,
                dedit_rows["p2_explicit_bidir_ids"],
                dedit_rows["p2_explicit_bidir_profile"],
            ),
            "dedit_p3_full31": proposal_payload(
                tokenizer,
                dedit_rows["p3_ids"],
                dedit_rows["p3_profile"],
            ),
            "dedit_p3_causal_recursive_full31": proposal_payload(
                tokenizer,
                dedit_rows["p3_causal_recursive_ids"],
                dedit_rows["p3_causal_recursive_profile"],
            ),
            "dedit_p3_explicit_bidir_recursive_full31": (
                proposal_payload(
                    tokenizer,
                    dedit_rows["p3_explicit_bidir_recursive_ids"],
                    dedit_rows[
                        "p3_explicit_bidir_recursive_profile"
                    ],
                )
            ),
        }
        comparisons = {
            "domino_vs_dedit_p1": comparison_payload(
                arms["dedit_p1_common16"],
                arms["domino_causal_common16"],
            ),
            "dedit_p2_vs_p1": comparison_payload(
                arms["dedit_p1_common16"],
                arms["dedit_p2_common16"],
            ),
            "dedit_p2_causal_vs_p1": comparison_payload(
                arms["dedit_p1_common16"],
                arms["dedit_p2_causal_common16"],
            ),
            "dedit_p2_bidir_vs_causal": comparison_payload(
                arms["dedit_p2_causal_common16"],
                arms["dedit_p2_explicit_bidir_common16"],
            ),
            "dedit_p3_vs_p1": comparison_payload(
                arms["dedit_p1_common16"],
                arms["dedit_p3_common16"],
            ),
            "dedit_p3_causal_recursive_vs_p1": comparison_payload(
                arms["dedit_p1_common16"],
                arms["dedit_p3_causal_recursive_common16"],
            ),
            "dedit_p3_bidir_vs_causal_recursive": comparison_payload(
                arms["dedit_p3_causal_recursive_common16"],
                arms[
                    "dedit_p3_explicit_bidir_recursive_common16"
                ],
            ),
            "dedit_p2_native_vs_explicit_bidir": comparison_payload(
                arms["dedit_p2_common16"],
                arms["dedit_p2_explicit_bidir_common16"],
            ),
            "dedit_p3_native_vs_explicit_bidir": comparison_payload(
                arms["dedit_p3_common16"],
                arms[
                    "dedit_p3_explicit_bidir_recursive_common16"
                ],
            ),
            "dedit_p3_vs_domino": comparison_payload(
                arms["domino_causal_common16"],
                arms["dedit_p3_common16"],
            ),
        }

        prefix_ids = [
            int(token_id) for token_id in output_ids[0, :start].tolist()
        ]
        natural_emitted = trajectory_accepted + 1
        remaining = max_length - start
        emitted = min(natural_emitted, remaining)
        horizon_truncated = natural_emitted > remaining
        stop_position = first_stop_position(
            trajectory_candidate[0, :emitted], stop_token_ids
        )
        stop_truncated = False
        if stop_position is not None:
            stop_truncated = stop_position + 1 < emitted
            emitted = stop_position + 1
        emitted_ids = [
            int(token_id)
            for token_id in trajectory_candidate[0, :emitted].tolist()
        ]

        event = {
            "round_index": len(events),
            "generated_offset": int(start - input_length),
            "prefix_token_sha256": token_sha256(prefix_ids),
            "context_tail_ids": [
                int(token_id)
                for token_id in output_ids[
                    0, max(0, start - 64) : start + 1
                ].tolist()
            ],
            "context_tail_text": decode_ids(
                tokenizer,
                [
                    int(token_id)
                    for token_id in output_ids[
                        0, max(0, start - 64) : start + 1
                    ].tolist()
                ],
            ),
            "anchor_id": int(anchor[0, 0].item()),
            "anchor_text": decode_ids(
                tokenizer, [int(anchor[0, 0].item())]
            ),
            "trajectory": TRAJECTORY,
            "trajectory_accepted_proposals": trajectory_accepted,
            "trajectory_target_posterior_ids": [
                int(token_id)
                for token_id in trajectory_posterior[0, :-1].tolist()
            ],
            "arms": arms,
            "intermediate": intermediate,
            "comparisons": comparisons,
            "protocol": {
                "shared_state_source": "dedit_w32_p1",
                "common_proposals": COMMON_PROPOSALS,
                "dedit_right_context_proposals": DEDIT_PROPOSALS,
                "counterfactual_edit_attention": (
                    "all cached and fresh target context visible; "
                    "strictly lower-triangular including diagonal "
                    "within the 32-token proposal canvas"
                ),
                "counterfactual_p1_fixed": True,
                "counterfactual_recursive_passes": [2, 3],
                "primary_contrast": (
                    "explicit_all_visible_mask_vs_explicit_causal_mask"
                ),
                "native_bidir_role": (
                    "trajectory_and_original_table_reproduction_only"
                ),
                "domino_shared_p0_fixed": True,
                "domino_parallel_logits_source": "domino_800k_w16",
                "dedit_final_pass": 3,
            },
            "mask_control": dedit_rows["mask_control"],
            "trajectory_emission": {
                "natural_emitted": int(natural_emitted),
                "emitted": int(emitted),
                "emitted_ids": emitted_ids,
                "emitted_text": decode_ids(tokenizer, emitted_ids),
                "stop_hit": stop_position is not None,
                "stop_source": (
                    "candidate" if stop_position is not None else None
                ),
                "stop_truncated": stop_truncated,
                "horizon_truncated": horizon_truncated,
                "terminal_bonus_emitted": False,
                "terminal_bonus_id": None,
                "terminal_bonus_text": None,
            },
        }
        events.append(event)

        output_ids[:, start : start + emitted] = trajectory_candidate[
            :, :emitted
        ]
        trajectory_lengths.append(int(trajectory_accepted) + 1)
        start += emitted
        target_cache.crop(start)
        if stop_position is not None or horizon_truncated or start >= max_length:
            del trajectory_output
            break

        next_token = trajectory_posterior[:, trajectory_accepted]
        output_ids[:, start] = next_token
        next_token_id = int(next_token[0].item())
        if next_token_id in stop_token_ids:
            event["trajectory_emission"].update(
                {
                    "stop_hit": True,
                    "stop_source": "target_bonus",
                    "terminal_bonus_emitted": True,
                    "terminal_bonus_id": next_token_id,
                    "terminal_bonus_text": decode_ids(
                        tokenizer, [next_token_id]
                    ),
                }
            )
            start += 1
            del trajectory_output
            break

        target_hidden = extract_context_feature(
            trajectory_output.hidden_states, dedit.target_layer_ids
        )[:, :emitted, :]
        del trajectory_output

    generated = [
        int(token_id)
        for token_id in output_ids[0, input_length:start].tolist()
    ]
    return {
        "output_tokens": len(generated),
        "output_token_ids": generated,
        "output_sha256": token_sha256(generated),
        "steps": len(events),
        "trajectory_natural_tau": (
            sum(trajectory_lengths) / len(trajectory_lengths)
            if trajectory_lengths
            else 0.0
        ),
        "trajectory_acceptance_lengths": trajectory_lengths,
        "events": events,
    }


def build_turn_inputs(
    tokenizer,
    suite_manifest: dict[str, Any],
    baseline_rows: dict[tuple[int, int], dict[str, Any]],
    max_prompts: int | None,
) -> list[dict[str, Any]]:
    prompts = suite_manifest["prompts"]
    if max_prompts is not None:
        prompts = prompts[:max_prompts]

    work: list[dict[str, Any]] = []
    for manifest_position, prompt in enumerate(prompts):
        messages: list[dict[str, str]] = []
        original_index = int(prompt["original_index"])
        for turn_index, user_content in enumerate(prompt["turns"]):
            messages.append({"role": "user", "content": user_content})
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            input_ids = tokenizer.encode(text, return_tensors="pt")
            input_hash = token_sha256(
                [int(token_id) for token_id in input_ids[0].tolist()]
            )
            key = (original_index, turn_index)
            requires_baseline = len(prompt["turns"]) > 1
            baseline, baseline_input_match = select_aligned_baseline(
                baseline_rows,
                key,
                input_hash,
                required=requires_baseline,
            )
            work.append(
                {
                    "manifest_position": manifest_position,
                    "original_index": original_index,
                    "turn_index": turn_index,
                    "turns_sha256": prompt["turns_sha256"],
                    "turn_user_sha256": hashlib.sha256(
                        user_content.encode("utf-8")
                    ).hexdigest(),
                    "input_ids": input_ids,
                    "input_tokens": int(input_ids.shape[1]),
                    "input_token_sha256": input_hash,
                    "baseline_input_match": baseline_input_match,
                    "baseline_output_tokens": (
                        int(baseline["baseline_output_tokens"])
                        if baseline is not None
                        else None
                    ),
                    "baseline_output_sha256": (
                        baseline["baseline_output_sha256"]
                        if baseline is not None
                        else None
                    ),
                }
            )
            if turn_index + 1 < len(prompt["turns"]):
                messages.append(
                    {
                        "role": "assistant",
                        "content": baseline["baseline_output_text"],
                    }
                )
    return work


@torch.inference_mode()
def generate_direct_reference(
    target,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    stop_token_ids: list[int],
) -> list[int]:
    device = next(target.parameters()).device
    input_ids = input_ids.to(device)
    generated = target.generate(
        input_ids,
        attention_mask=torch.ones_like(input_ids),
        do_sample=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=stop_token_ids,
        pad_token_id=stop_token_ids[0],
        use_cache=True,
    )
    return [
        int(token_id)
        for token_id in generated[0, input_ids.shape[1] :].tolist()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest-key", required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-prompts", type=int)
    parser.add_argument("--direct-reference", action="store_true")
    parser.add_argument("--validate-mask-control", action="store_true")
    return parser.parse_args()


def distributed_context() -> tuple[int, int, int]:
    if "RANK" in os.environ:
        torch_dist.init_process_group(backend="nccl", init_method="env://")
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def main() -> int:
    args = parse_args()
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.manifest_key not in config["manifests"]:
        raise ValueError(f"unknown manifest key {args.manifest_key}")
    manifest_spec = config["manifests"][args.manifest_key]
    manifest_path = Path(manifest_spec["path"])
    verify_file(manifest_path, manifest_spec["sha256"])
    config_sha256 = sha256_file(args.config)
    evaluator_sha256 = sha256_file(__file__)

    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    rank, local_rank, world_size = distributed_context()
    device = torch.device(f"cuda:{local_rank}")
    (
        target,
        tokenizer,
        domino,
        dedit,
        extract_context_feature,
        model_metadata,
    ) = load_exact_models(config, device)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.suite not in manifest["suites"]:
        raise ValueError(f"unknown suite {args.suite}")
    baseline_path = None
    if args.manifest_key == "general":
        candidate = Path(config["general_baseline_root"]) / f"{args.suite}.jsonl"
        if candidate.exists():
            baseline_path = candidate
    baseline_rows, baseline_sha256 = load_baseline_rows(baseline_path)
    work = build_turn_inputs(
        tokenizer,
        manifest["suites"][args.suite],
        baseline_rows,
        args.max_prompts,
    )

    stop_token_ids = sorted(
        set(
            normalize_token_ids(target.generation_config.eos_token_id)
            + normalize_token_ids(tokenizer.eos_token_id)
        )
    )
    identity = {
        "schema_version": 1,
        "suite": args.suite,
        "manifest_key": args.manifest_key,
        "manifest_sha256": manifest_spec["sha256"],
        "prompt_set_sha256": manifest["suites"][args.suite][
            "prompt_set_sha256"
        ],
        "baseline_sha256": baseline_sha256,
        "config_sha256": config_sha256,
        "evaluator_sha256": evaluator_sha256,
        "max_new_tokens": args.max_new_tokens,
        "max_prompts": args.max_prompts,
        "trajectory": TRAJECTORY,
        "direct_reference": args.direct_reference,
        "world_size": world_size,
        "temperature": 0,
        "enable_thinking": False,
        "common_proposals": COMMON_PROPOSALS,
        "dedit_passes": 3,
        "counterfactual": "fixed_p1_causal_edit_passes_2_and_3",
        "validate_mask_control": args.validate_mask_control,
    }
    identity_sha256 = canonical_sha256(identity)
    meta = {
        "complete": False,
        "identity": identity,
        "identity_sha256": identity_sha256,
        "expected_response_inputs": len(work),
        "expected_records": len(work),
        "baseline_input_match_counts": {
            label: sum(
                str(item["baseline_input_match"]) == label
                for item in work
            )
            for label in ("True", "False", "None")
        },
        "model_metadata": model_metadata,
        "config": config,
        "environment": {
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(device),
        },
    }
    meta_path = args.output_dir / "meta.json"
    if rank == 0:
        if meta_path.exists():
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing["identity_sha256"] != identity_sha256:
                raise RuntimeError(
                    f"{meta_path} belongs to a different experiment"
                )
        else:
            atomic_write_json(meta_path, meta)
    if torch_dist.is_initialized():
        torch_dist.barrier()

    shard_path = args.output_dir / "shards" / f"rank-{rank:05d}.jsonl"
    existing_rows, repaired = load_jsonl_and_repair_tail(shard_path)
    completed_keys = set()
    for row in existing_rows:
        key = row.get("record_key")
        if not key or key in completed_keys:
            raise RuntimeError(f"{shard_path}: duplicate or missing record key")
        completed_keys.add(key)
    if repaired:
        print(f"rank {rank}: repaired incomplete JSONL tail", flush=True)

    started = time.perf_counter()
    completed_now = 0
    rank_work = [
        row
        for row in work
        if int(row["manifest_position"]) % world_size == rank
    ]
    for work_index, item in enumerate(rank_work):
        record_key = (
            f"{args.manifest_key}:{args.suite}:"
            f"{item['manifest_position']}:{item['original_index']}:"
            f"{item['turn_index']}:{TRAJECTORY}"
        )
        if record_key in completed_keys:
            continue

        direct_reference_ids = (
            generate_direct_reference(
                target,
                item["input_ids"],
                args.max_new_tokens,
                stop_token_ids,
            )
            if args.direct_reference
            else None
        )
        direct_reference_sha256 = (
            token_sha256(direct_reference_ids)
            if direct_reference_ids is not None
            else None
        )
        response_started = time.perf_counter()
        result = measure_response(
            extract_context_feature,
            target,
            tokenizer,
            domino,
            dedit,
            item["input_ids"],
            args.max_new_tokens,
            stop_token_ids,
            args.validate_mask_control,
        )
        result.update(
            {
                "schema_version": 1,
                "record_type": "response_trajectory",
                "complete": True,
                "record_key": record_key,
                "manifest_key": args.manifest_key,
                "suite": args.suite,
                "manifest_position": item["manifest_position"],
                "original_index": item["original_index"],
                "turn_index": item["turn_index"],
                "turns_sha256": item["turns_sha256"],
                "turn_user_sha256": item["turn_user_sha256"],
                "input_tokens": item["input_tokens"],
                "input_token_sha256": item["input_token_sha256"],
                "baseline_input_match": item["baseline_input_match"],
                "baseline_output_tokens": item["baseline_output_tokens"],
                "baseline_output_sha256": item[
                    "baseline_output_sha256"
                ],
                "reference_kind": (
                    "same_horizon_direct_target"
                    if direct_reference_ids is not None
                    else (
                        "frozen_full_baseline"
                        if item["baseline_output_sha256"] is not None
                        else "none"
                    )
                ),
                "reference_output_tokens": (
                    len(direct_reference_ids)
                    if direct_reference_ids is not None
                    else item["baseline_output_tokens"]
                ),
                "reference_output_sha256": (
                    direct_reference_sha256
                    if direct_reference_sha256 is not None
                    else item["baseline_output_sha256"]
                ),
                "trajectory": TRAJECTORY,
                "validate_mask_control": args.validate_mask_control,
                "output_matches_reference": (
                    result["output_sha256"]
                    == (
                        direct_reference_sha256
                        if direct_reference_sha256 is not None
                        else item["baseline_output_sha256"]
                    )
                    if (
                        direct_reference_sha256 is not None
                        or item["baseline_output_sha256"] is not None
                    )
                    else None
                ),
                "elapsed_s": time.perf_counter() - response_started,
                "rank": rank,
                "world_size": world_size,
                "identity_sha256": identity_sha256,
            }
        )
        append_jsonl_durable(shard_path, result)
        completed_keys.add(record_key)
        completed_now += 1
        print(
            f"rank {rank} input {work_index + 1}/{len(rank_work)} "
            f"steps={result['steps']} "
            f"tau={result['trajectory_natural_tau']:.4f} "
            f"reference={result['output_matches_reference']}",
            flush=True,
        )

    if torch_dist.is_initialized():
        torch_dist.barrier()
    if rank == 0:
        meta["complete"] = True
        meta["rank0_elapsed_s"] = time.perf_counter() - started
        atomic_write_json(meta_path, meta)

    del dedit, domino, target
    gc.collect()
    torch.cuda.empty_cache()
    if torch_dist.is_initialized():
        torch_dist.destroy_process_group()
    print(
        f"rank {rank}: finished, appended {completed_now} records to "
        f"{shard_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
