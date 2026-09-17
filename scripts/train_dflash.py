#!/usr/bin/env python3
# coding=utf-8
"""DFlash Training Script."""

import argparse
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import time
import warnings
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.distributed as dist
from accelerate.utils import set_seed
from torch.distributed.fsdp import BackwardPrefetch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer

from datasets import load_dataset
from specforge.args import SGLangBackendArgs, TrackerArgs
from specforge.core.dflash import OnlineDFlashModel
from specforge.data import build_eagle3_dataset, prepare_dp_dataloaders
from specforge.distributed import destroy_distributed, get_dp_group, init_distributed
from specforge.modeling.draft.dflash import DFlashDraftModel
from specforge.modeling.target.dflash_target_model import (
    DFlashTargetModel,
    get_dflash_target_model,
)
from specforge.modeling.target.target_utils import TargetEmbeddingsAndHead
from specforge.optimizer import BF16Optimizer
from specforge.tracker import create_tracker
from specforge.training_steps import (
    accumulation_group_size,
    optimizer_update_due,
    planned_optimizer_steps,
    require_matching_block_size,
    restore_training_progress,
)
from specforge.utils import (
    get_last_checkpoint,
    get_local_device,
    print_on_rank0,
    print_with_rank,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train DFlash Draft Model")

    model_group = parser.add_argument_group("model")
    model_group.add_argument("--target-model-path", type=str, required=True)
    model_group.add_argument("--target-snapshot-metadata", type=str, default=None)
    model_group.add_argument(
        "--require-pinned-target-snapshot",
        action="store_true",
        help=(
            "Require a local immutable target snapshot and validate it against "
            "the launcher-generated metadata."
        ),
    )
    model_group.add_argument(
        "--target-model-backend",
        type=str,
        default="hf",
        choices=["sglang", "hf"],
        help="Backend for target model: 'sglang' (service) or 'hf' (local)",
    )
    model_group.add_argument("--draft-config-path", type=str, default=None)
    model_group.add_argument("--block-size", type=int, default=16)
    model_group.add_argument("--num-draft-layers", type=int, default=1)
    model_group.add_argument(
        "--mask-token-id",
        type=int,
        default=None,
        help="MASK token ID. If not provided, auto-detect from tokenizer.",
    )
    model_group.add_argument(
        "--attention-backend",
        type=str,
        default="flex_attention",
        choices=["eager", "sdpa", "flex_attention"],
        help="Attention backend for draft model.",
    )
    model_group.add_argument(
        "--pass1-attention-mode",
        type=str,
        default="bidirectional",
        choices=["bidirectional", "causal"],
        help="Intra-block visibility for pass 1.",
    )
    model_group.add_argument(
        "--pass2-attention-mode",
        type=str,
        default="bidirectional",
        choices=["bidirectional", "causal"],
        help="Intra-block visibility for the OPUT refinement pass.",
    )
    model_group.add_argument(
        "--trust-remote-code", action="store_true", help="Trust remote code"
    )
    model_group.add_argument(
        "--num-anchors",
        type=int,
        default=512,
        help="Number of anchor positions per sequence",
    )
    model_group.add_argument(
        "--loss-decay-gamma",
        type=float,
        default=None,
        help="Gamma for exponential loss decay weighting (paper Eq.4). "
        "Suggested: 7 for block_size=16, 5 for 10, 4 for 8. None disables. "
        "Only applies when --loss-type dflash.",
    )
    model_group.add_argument(
        "--loss-type",
        type=str,
        default="dflash",
        choices=[
            "dflash",
            "dpace",
            "dpace-cumulative-confidence-only",
            "dpace-continuation-value-only",
        ],
        help=("Loss variant. Use dpace for Dynamic Position-Aware Cross-Entropy."),
    )
    model_group.add_argument(
        "--dpace-alpha",
        type=float,
        default=0.5,
        help="Smoothing alpha for D-PACE position weights.",
    )
    model_group.add_argument(
        "--embedding-key",
        type=str,
        default=None,
        help="Embedding weight key in the target model. "
        "Default: 'model.embed_tokens.weight' for standard models, "
        "'model.language_model.embed_tokens.weight' for multimodal models like Qwen3.5-A3B.",
    )
    model_group.add_argument(
        "--lm-head-key",
        type=str,
        default=None,
        help="LM head weight key in the target model. Default: 'lm_head.weight'.",
    )
    model_group.add_argument(
        "--oput",
        action="store_true",
        help="Enable OPUT (On-Policy Unmasking Training): second forward pass on "
        "model's own predictions to learn self-correction.",
    )
    model_group.add_argument(
        "--oput-mode",
        type=str,
        default="standard",
        choices=["standard", "gt_guided"],
        help="OPUT variant: 'standard' = pass2 input is all pass-1 preds, loss on all; "
        "'gt_guided' = pass2 input replaces high-conf positions with GT, loss only on remaining.",
    )
    model_group.add_argument(
        "--oput-conf-threshold",
        type=float,
        default=0.5,
        help="For gt_guided mode: confidence threshold above which positions get GT input.",
    )
    model_group.add_argument(
        "--oput-pass1-loss",
        type=str,
        default="high",
        choices=["all", "high"],
        help="For gt_guided mode: apply pass-1 loss on all positions or only "
        "high-confidence positions.",
    )
    model_group.add_argument(
        "--oput-pass2-loss",
        type=str,
        default="low",
        choices=["all", "low"],
        help="For gt_guided mode: apply pass-2 loss on all positions or only "
        "low-confidence positions.",
    )
    model_group.add_argument(
        "--oput-pass2-fill",
        type=str,
        default="mask",
        choices=["mask", "token", "mixed"],
        help="For gt_guided mode: fill low-conf pass-2 positions with MASK, pass-1 preds "
        "(token), or mixed (mid-conf preds + lowest-conf MASK).",
    )
    model_group.add_argument(
        "--oput-mixed-threshold",
        type=float,
        default=0.2,
        help="For gt_guided mixed fill: conf above this uses pass-1 pred, below stays MASK.",
    )
    model_group.add_argument(
        "--ce-alpha",
        type=float,
        default=1.0,
        help="Coefficient on the original hard-label CE objective.",
    )
    model_group.add_argument(
        "--l1-alpha",
        type=float,
        default=0.0,
        help=(
            "Coefficient on the full probability L1 distance "
            "sum_v |p_draft(v)-p_target(v)|."
        ),
    )
    model_group.add_argument(
        "--l1-scope",
        type=str,
        default="all",
        choices=["all", "high_conf", "overwrite"],
        help="L1 token scope: all valid supervised positions, high-confidence "
        "positions, or true high-confidence GT overwrites.",
    )
    model_group.add_argument(
        "--l1-pass",
        type=str,
        default="both",
        choices=["pass1", "pass2", "both"],
        help="Apply probability L1 to pass 1, pass 2, or both.",
    )
    model_group.add_argument(
        "--l1-token-chunk-size",
        type=int,
        default=64,
        help="Selected-token chunk size used to materialize target vocabulary logits.",
    )

    dataset_group = parser.add_argument_group("dataset")
    dataset_group.add_argument("--train-data-path", type=str, required=True)
    dataset_group.add_argument("--eval-data-path", type=str, default=None)
    dataset_group.add_argument("--chat-template", type=str, default="qwen")
    dataset_group.add_argument("--is-preformatted", action="store_true")
    dataset_group.add_argument("--dataloader-num-workers", type=int, default=8)
    dataset_group.add_argument(
        "--build-dataset-num-proc",
        type=int,
        default=int(os.environ.get("SPECFORGE_DATA_NUM_PROC", 8)),
    )

    training_group = parser.add_argument_group("training")
    training_group.add_argument("--num-epochs", type=int, default=6)
    training_group.add_argument("--batch-size", type=int, default=1)
    training_group.add_argument("--learning-rate", type=float, default=6e-4)
    training_group.add_argument("--max-length", type=int, default=3072)
    training_group.add_argument("--warmup-ratio", type=float, default=0.04)
    training_group.add_argument("--max-grad-norm", type=float, default=1.0)
    training_group.add_argument("--accumulation-steps", type=int, default=1)
    training_group.add_argument("--seed", type=int, default=42)
    training_group.add_argument("--resume", action="store_true")
    training_group.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help=(
            "Load draft model weights from this checkpoint while starting a fresh "
            "optimizer, scheduler, epoch, and optimizer-step counter."
        ),
    )
    training_group.add_argument(
        "--stop-after-step",
        type=int,
        default=None,
        help=(
            "Stop after this many optimizer updates without changing the "
            "scheduler's planned total. The stopping update is checkpointed."
        ),
    )

    output_group = parser.add_argument_group("output")
    output_group.add_argument("--output-dir", type=str, required=True)
    output_group.add_argument("--cache-dir", type=str, default="./cache")
    output_group.add_argument("--log-interval", type=int, default=50)
    output_group.add_argument("--eval-interval", type=int, default=1000)
    output_group.add_argument("--save-interval", type=int, default=1000)

    optimization_group = parser.add_argument_group("optimization")
    optimization_group.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="The size of the tensor parallel for the target model",
    )

    tracker_group = parser.add_argument_group("tracker")
    TrackerArgs.add_args(tracker_group)

    dist_group = parser.add_argument_group("distributed")
    dist_group.add_argument("--dist-timeout", type=int, default=30)

    # SGLang specific args
    sglang_group = parser.add_argument_group("sglang backend")
    SGLangBackendArgs.add_args(sglang_group)

    return parser.parse_args()


def validate_target_snapshot(args) -> None:
    metadata_value = args.target_snapshot_metadata
    if args.require_pinned_target_snapshot and not metadata_value:
        raise ValueError(
            "--require-pinned-target-snapshot needs --target-snapshot-metadata"
        )
    if not metadata_value:
        return

    target_path = Path(args.target_model_path).resolve()
    metadata_path = Path(metadata_value).resolve()
    if not target_path.is_dir():
        raise FileNotFoundError(
            f"pinned target must be a local snapshot directory: {target_path}"
        )
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1:
        raise ValueError("unsupported target snapshot metadata schema")
    revision = metadata.get("revision", "")
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("target revision is not an exact commit SHA")
    recorded_path = Path(metadata["snapshot_path"]).resolve()
    if recorded_path != target_path:
        raise ValueError(
            f"target snapshot path differs from metadata: {target_path} != "
            f"{recorded_path}"
        )
    if target_path.name != revision:
        raise ValueError("target snapshot directory does not match its revision")

    config_path = target_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    actual_config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if actual_config_sha256 != metadata.get("config_sha256"):
        raise ValueError("target config does not match the pinned snapshot metadata")

    args.target_model_id = metadata["model_id"]
    args.target_model_revision = revision
    args.target_config_sha256 = actual_config_sha256


def build_models(args) -> Tuple[DFlashTargetModel, DFlashDraftModel]:
    """Build target model (backend wrapper) and draft model."""
    print_on_rank0(
        f"Loading target model from {args.target_model_path} using {args.target_model_backend} backend"
    )

    target_model_kwargs = {}
    if args.target_model_backend == "sglang":
        target_model_kwargs = SGLangBackendArgs.from_args(args).to_kwargs()

    device = get_local_device()
    device_type = device.type

    target_model = get_dflash_target_model(
        pretrained_model_name_or_path=args.target_model_path,
        backend=args.target_model_backend,
        torch_dtype=torch.bfloat16,
        device=device_type if args.target_model_backend == "hf" else None,
        trust_remote_code=args.trust_remote_code,
        **target_model_kwargs,
    )

    if args.draft_config_path:
        draft_config = AutoConfig.from_pretrained(args.draft_config_path)
        print_on_rank0(f"Loaded draft config from {args.draft_config_path}")
        if hasattr(draft_config, "block_size"):
            require_matching_block_size(
                draft_config.block_size,
                args.block_size,
            )
    else:
        target_config = AutoConfig.from_pretrained(args.target_model_path)
        draft_config = AutoConfig.from_pretrained(args.target_model_path)
        draft_config.num_hidden_layers = args.num_draft_layers
        draft_config.block_size = args.block_size
        draft_config.num_target_layers = target_config.num_hidden_layers
        print_on_rank0("Auto-generated draft config from target model")

    if not hasattr(draft_config, "dflash_config") or draft_config.dflash_config is None:
        draft_config.dflash_config = {}

    draft_config._attn_implementation = args.attention_backend
    print_on_rank0(f"Using attention backend: {args.attention_backend}")

    draft_model = DFlashDraftModel(draft_config).to(device=device, dtype=torch.bfloat16)

    target_model.set_capture_layers(draft_model.target_layer_ids)

    print_on_rank0(
        f"Draft config: block_size={draft_config.block_size}, "
        f"num_hidden_layers={draft_config.num_hidden_layers}, "
        f"num_target_layers={draft_config.num_target_layers}"
    )
    print_on_rank0(
        f"Draft model parameters: {sum(p.numel() for p in draft_model.parameters()):,}"
    )

    return target_model, draft_model


def build_dataloader(args, tokenizer) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Build train and eval dataloaders."""
    import hashlib

    cache_params_string = (
        f"{args.train_data_path}-"
        f"{args.max_length}-"
        f"{args.chat_template}-"
        f"{args.target_model_path}"
    )
    cache_key = hashlib.md5(cache_params_string.encode()).hexdigest()

    train_dataset = load_dataset("json", data_files=args.train_data_path)["train"]
    train_eagle3_dataset = build_eagle3_dataset(
        dataset=train_dataset,
        tokenizer=tokenizer,
        chat_template=args.chat_template,
        max_length=args.max_length,
        is_preformatted=args.is_preformatted,
        cache_dir=os.path.join(args.cache_dir, "processed_dataset"),
        cache_key=cache_key,
        num_proc=args.build_dataset_num_proc,
    )

    min_loss_tokens = 2 * args.block_size
    original_size = len(train_eagle3_dataset)
    train_eagle3_dataset = train_eagle3_dataset.filter(
        lambda x: x["loss_mask"].sum() >= min_loss_tokens
    )
    print_on_rank0(
        f"Filtered train dataset: {original_size} -> {len(train_eagle3_dataset)} samples"
    )

    train_dataloader = prepare_dp_dataloaders(
        train_eagle3_dataset,
        args.batch_size,
        num_workers=args.dataloader_num_workers,
        shuffle=True,
        process_group=get_dp_group(),
    )

    eval_dataloader = None
    if args.eval_data_path:
        eval_dataset = load_dataset("json", data_files=args.eval_data_path)["train"]
        eval_eagle3_dataset = build_eagle3_dataset(
            dataset=eval_dataset,
            tokenizer=tokenizer,
            chat_template=args.chat_template,
            max_length=args.max_length,
            is_preformatted=args.is_preformatted,
        )
        eval_dataloader = prepare_dp_dataloaders(
            eval_eagle3_dataset,
            args.batch_size,
            num_workers=args.dataloader_num_workers,
            shuffle=False,
            process_group=get_dp_group(),
        )

    return train_dataloader, eval_dataloader


def save_checkpoint(
    args,
    epoch,
    optimizer_step,
    micro_step,
    micro_step_in_epoch,
    dflash_model,
    draft_model,
    optimizer,
):
    """Save checkpoint."""
    save_dir = os.path.join(args.output_dir, f"epoch_{epoch}_step_{optimizer_step}")
    if dist.get_rank() == 0:
        os.makedirs(save_dir, exist_ok=True)
    dist.barrier()

    with FSDP.state_dict_type(dflash_model, StateDictType.FULL_STATE_DICT):
        state_dict = dflash_model.state_dict()
        draft_state_dict = {
            k.replace("draft_model.", ""): v
            for k, v in state_dict.items()
            if "draft_model." in k
        }

        if dist.get_rank() == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "optimizer_step": optimizer_step,
                    "global_step": optimizer_step,
                    "micro_step": micro_step,
                    "micro_step_in_epoch": micro_step_in_epoch,
                    "step_unit": "optimizer_update",
                    "args": args,
                    **optimizer.state_dict(),
                },
                os.path.join(save_dir, "training_state.pt"),
            )

            draft_model.save_pretrained(save_dir, state_dict=draft_state_dict)

            modeling_src = os.path.join(
                os.path.dirname(__file__),
                "..",
                "specforge",
                "modeling",
                "draft",
                "dflash.py",
            )
            modeling_dst = os.path.join(save_dir, "dflash.py")
            if os.path.exists(modeling_src):
                shutil.copy(modeling_src, modeling_dst)

            print_on_rank0(f"Saved checkpoint to {save_dir}")

    dist.barrier()


def record_metrics(
    args,
    loss: float,
    accuracy: float,
    loss_metrics,
    optimizer_step: int,
    total_steps: int,
    tracker,
    optimizer,
    train_dataloader=None,
    mode: str = "train",
) -> None:
    logdict = {}

    if mode == "train" and optimizer is not None:
        logdict["train/lr"] = optimizer.get_learning_rate()

    logdict[f"{mode}/loss"] = loss
    logdict[f"{mode}/accuracy"] = accuracy
    for name, value in loss_metrics.items():
        logdict[f"{mode}/{name}"] = value

    valid_tokens = max(loss_metrics["valid_tokens"], 1e-6)
    selected_fraction = loss_metrics["l1_selected_tokens"] / valid_tokens
    high_conf_fraction = loss_metrics["high_conf_tokens"] / valid_tokens
    overwrite_fraction = loss_metrics["overwrite_tokens"] / valid_tokens
    logdict[f"{mode}/l1_selected_fraction"] = selected_fraction
    logdict[f"{mode}/high_conf_fraction"] = high_conf_fraction
    logdict[f"{mode}/overwrite_fraction"] = overwrite_fraction

    print_on_rank0(
        f"{mode.capitalize()} - Optimizer step {optimizer_step} "
        f"[{optimizer_step}/{total_steps}], "
        f"Loss: {loss:.4f}, CE: {loss_metrics['ce_loss']:.4f}, "
        f"L1: {loss_metrics['l1_loss']:.4f}, Acc: {accuracy:.4f}, "
        f"L1 tokens: {selected_fraction:.4f}, "
        f"high-conf: {high_conf_fraction:.4f}, overwrite: {overwrite_fraction:.4f}"
    )

    tracker.log(logdict, step=optimizer_step)


def main():

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logging.getLogger().setLevel(logging.INFO)
    warnings.filterwarnings(
        "ignore",
        "The .grad attribute of a Tensor that is not a leaf Tensor is being accessed",
    )

    args = parse_args()
    validate_target_snapshot(args)
    if args.resume and args.init_checkpoint:
        raise ValueError("--resume and --init-checkpoint are mutually exclusive")
    if args.init_checkpoint and not os.path.isdir(args.init_checkpoint):
        raise FileNotFoundError(args.init_checkpoint)
    set_seed(args.seed)

    init_distributed(timeout=args.dist_timeout, tp_size=args.tp_size)
    print_with_rank("Initialized distributed")

    draft_model_last_checkpoint = None
    if args.resume and os.path.isdir(args.output_dir):
        draft_model_last_checkpoint, _ = get_last_checkpoint(args.output_dir)
        print(f"Last checkpoint detected: {draft_model_last_checkpoint}")

    # If resuming, load config from checkpoint to ensure consistency
    if draft_model_last_checkpoint:
        checkpoint_config_path = os.path.join(
            draft_model_last_checkpoint, "config.json"
        )
        if os.path.exists(checkpoint_config_path):
            print(f"Loading draft config from checkpoint: {checkpoint_config_path}")
            args.draft_config_path = checkpoint_config_path

    target_model, draft_model = build_models(args)

    resume_state = None
    if draft_model_last_checkpoint:
        loaded_model = DFlashDraftModel.from_pretrained(
            draft_model_last_checkpoint, torch_dtype=torch.bfloat16
        )
        draft_model.load_state_dict(loaded_model.state_dict())
        del loaded_model
        print("Loaded draft model weights from checkpoint")

        training_state_path = os.path.join(
            draft_model_last_checkpoint, "training_state.pt"
        )
        if not os.path.exists(training_state_path):
            raise FileNotFoundError(
                f"--resume requires optimizer state: {training_state_path}"
            )
        resume_state = torch.load(
            training_state_path, map_location="cpu", weights_only=False
        )
        print(
            f"Will restore checkpoint epoch {resume_state['epoch']} at "
            f"optimizer step "
            f"{resume_state.get('optimizer_step', resume_state['global_step'])}"
        )
    elif args.init_checkpoint:
        source_config = AutoConfig.from_pretrained(args.init_checkpoint)
        target_config = draft_model.config
        architecture_fields = (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_hidden_layers",
            "num_key_value_heads",
            "num_target_layers",
            "vocab_size",
        )
        for field in architecture_fields:
            source_value = getattr(source_config, field, None)
            target_value = getattr(target_config, field, None)
            if source_value != target_value:
                raise ValueError(
                    f"init checkpoint architecture mismatch for {field}: "
                    f"{source_value!r} != {target_value!r}"
                )
        loaded_model = DFlashDraftModel.from_pretrained(
            args.init_checkpoint, torch_dtype=torch.bfloat16
        )
        draft_model.load_state_dict(loaded_model.state_dict(), strict=True)
        del loaded_model
        print_on_rank0(
            "Loaded draft model weights-only initialization from "
            f"{args.init_checkpoint}: "
            f"W{getattr(source_config, 'block_size', 'unknown')} -> "
            f"W{getattr(target_config, 'block_size', 'unknown')}; "
            "optimizer/scheduler/step counters remain fresh"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.target_model_path)

    if args.mask_token_id is not None:
        mask_token_id = args.mask_token_id
    elif tokenizer.mask_token_id is not None:
        mask_token_id = tokenizer.mask_token_id
    else:
        tokenizer.add_special_tokens({"mask_token": "<|MASK|>"})
        mask_token_id = tokenizer.mask_token_id
    print_on_rank0(f"Using mask_token_id: {mask_token_id}")

    draft_model.mask_token_id = mask_token_id
    draft_model.config.dflash_config["mask_token_id"] = mask_token_id
    draft_model.config.dflash_config["target_layer_ids"] = draft_model.target_layer_ids
    if hasattr(args, "target_model_revision"):
        draft_model.config.dflash_config["target_model_id"] = args.target_model_id
        draft_model.config.dflash_config["target_revision"] = args.target_model_revision
    print_on_rank0(f"dflash_config: {draft_model.config.dflash_config}")

    train_dataloader, eval_dataloader = build_dataloader(args, tokenizer)

    total_steps = planned_optimizer_steps(
        len(train_dataloader), args.num_epochs, args.accumulation_steps
    )
    print_on_rank0(f"Total optimizer updates: {total_steps}")
    if args.stop_after_step is not None:
        if args.stop_after_step <= 0:
            raise ValueError("--stop-after-step must be positive")
        if args.stop_after_step > total_steps:
            raise ValueError(
                f"--stop-after-step={args.stop_after_step} exceeds "
                f"planned total_steps={total_steps}"
            )
        print_on_rank0(
            f"Training will stop after optimizer update {args.stop_after_step}; "
            f"scheduler remains planned for {total_steps} updates"
        )

    device = get_local_device()
    device_type = device.type

    print_on_rank0("Loading target embeddings and head...")
    target_components = TargetEmbeddingsAndHead.from_pretrained(
        args.target_model_path,
        embed_key=args.embedding_key,
        lm_head_key=args.lm_head_key,
        device=device_type,
        trust_remote_code=args.trust_remote_code,
    )

    dflash_model = OnlineDFlashModel(
        draft_model=draft_model,
        target_lm_head=target_components.lm_head,
        target_embed_tokens=target_components.embed_tokens,
        block_size=draft_model.block_size,
        mask_token_id=mask_token_id,
        attention_backend=args.attention_backend,
        num_anchors=args.num_anchors,
        loss_decay_gamma=args.loss_decay_gamma,
        loss_type=args.loss_type,
        dpace_alpha=args.dpace_alpha,
        oput=args.oput,
        oput_mode=args.oput_mode,
        oput_conf_threshold=args.oput_conf_threshold,
        oput_pass1_loss=args.oput_pass1_loss,
        oput_pass2_loss=args.oput_pass2_loss,
        oput_pass2_fill=args.oput_pass2_fill,
        oput_mixed_threshold=args.oput_mixed_threshold,
        pass1_attention_mode=args.pass1_attention_mode,
        pass2_attention_mode=args.pass2_attention_mode,
        ce_alpha=args.ce_alpha,
        l1_alpha=args.l1_alpha,
        l1_scope=args.l1_scope,
        l1_pass=args.l1_pass,
        l1_token_chunk_size=args.l1_token_chunk_size,
    )

    # Wrap each transformer block as its own FSDP unit so that all-gather /
    # reduce-scatter overlap with compute. Without an auto_wrap_policy the
    # whole model is a single FSDP unit, forcing every collective onto the
    # critical path with no overlap. The block class is resolved from the
    # draft model's `_no_split_modules` so this stays architecture-agnostic
    # rather than hardcoding a specific decoder-layer class.
    fsdp_kwargs = dict(
        use_orig_params=True,
        forward_prefetch=True,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        limit_all_gathers=True,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        ),
        sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
    )
    block_names = set(getattr(draft_model, "_no_split_modules", None) or [])
    block_classes = {
        type(m) for m in dflash_model.modules() if type(m).__name__ in block_names
    }
    if block_classes:
        fsdp_kwargs["auto_wrap_policy"] = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=block_classes,
        )
    else:
        print_with_rank(
            "No _no_split_modules on draft model; falling back to single-unit "
            "FSDP wrap (no compute-comm overlap)."
        )
    dflash_model = FSDP(dflash_model, **fsdp_kwargs)
    print_with_rank("Initialized FSDP")

    start_epoch = 0
    optimizer_step = 0
    micro_step = 0
    resume_micro_step_in_epoch = 0

    optimizer = BF16Optimizer(
        draft_model,
        lr=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        warmup_ratio=args.warmup_ratio,
        total_steps=total_steps,
    )

    if resume_state is not None:
        optimizer.load_state_dict(resume_state)
        progress = restore_training_progress(
            resume_state,
            len(train_dataloader),
            args.accumulation_steps,
        )
        start_epoch = progress.epoch
        optimizer_step = progress.optimizer_step
        micro_step = progress.micro_step
        resume_micro_step_in_epoch = progress.micro_step_in_epoch
        del resume_state
        print_on_rank0(
            f"Restored optimizer/scheduler state: "
            f"epoch={start_epoch}, optimizer_step={optimizer_step}, "
            f"micro_step={micro_step}, "
            f"lr={optimizer.get_learning_rate():.6f}"
        )
    if optimizer_step > total_steps:
        raise ValueError(
            f"restored optimizer_step={optimizer_step} exceeds total={total_steps}"
        )
    if args.stop_after_step is not None and args.stop_after_step <= optimizer_step:
        raise ValueError(
            "--stop-after-step must exceed the restored optimizer step "
            f"({optimizer_step})"
        )

    print_on_rank0(f"Initializing tracker (report_to={args.report_to})...")
    tracker = create_tracker(args, args.output_dir)
    print_on_rank0("Tracker initialized successfully.")

    last_time = time.time()
    print_on_rank0(
        f"Starting training from epoch {start_epoch}, "
        f"optimizer_step={optimizer_step}, micro_step={micro_step}"
    )

    stop_training = False
    last_epoch = start_epoch
    last_micro_step_in_epoch = resume_micro_step_in_epoch
    last_saved_optimizer_step = -1
    training_performed = False
    dataloader_length = len(train_dataloader)
    for epoch in range(start_epoch, args.num_epochs):
        last_epoch = epoch
        train_dataloader.sampler.set_epoch(epoch)
        draft_model.train()

        if dist.get_rank() == 0:
            progress_bar = tqdm(
                train_dataloader, desc=f"Training Epoch {epoch}", leave=True
            )
        else:
            progress_bar = train_dataloader

        for step_in_epoch, data in enumerate(progress_bar):
            if epoch == start_epoch and step_in_epoch < resume_micro_step_in_epoch:
                continue
            training_performed = True
            micro_step += 1
            last_micro_step_in_epoch = step_in_epoch + 1

            input_ids = data["input_ids"].to(device, non_blocking=True)
            attention_mask = data["attention_mask"].to(device, non_blocking=True)
            loss_mask = data["loss_mask"].to(device, non_blocking=True)
            target_output = target_model.generate_dflash_data(
                input_ids, attention_mask, loss_mask
            )
            hidden_states = target_output.hidden_states.to(device, non_blocking=True)
            teacher_last_hidden_states = None
            if args.l1_alpha > 0:
                if target_output.last_hidden_states is None:
                    raise ValueError(
                        "target backend did not return final hidden states for L1"
                    )
                teacher_last_hidden_states = target_output.last_hidden_states.to(
                    device, non_blocking=True
                )

            loss, accuracy, loss_metrics = dflash_model(
                input_ids=input_ids,
                hidden_states=hidden_states,
                loss_mask=loss_mask,
                teacher_last_hidden_states=teacher_last_hidden_states,
            )

            accumulation_divisor = accumulation_group_size(
                step_in_epoch,
                dataloader_length,
                args.accumulation_steps,
            )
            (loss / accumulation_divisor).backward()

            should_update = optimizer_update_due(
                step_in_epoch,
                dataloader_length,
                args.accumulation_steps,
            )
            if should_update:
                optimizer.step()
                optimizer_step += 1

            if should_update and optimizer_step % args.log_interval == 0:
                loss_log = loss.clone()
                acc_log = accuracy.clone()
                dist.all_reduce(loss_log)
                dist.all_reduce(acc_log)
                loss_log = loss_log / dist.get_world_size()
                acc_log = acc_log / dist.get_world_size()
                reduced_loss_metrics = {}
                for name, value in loss_metrics.items():
                    reduced = value.float().clone()
                    dist.all_reduce(reduced)
                    reduced_loss_metrics[name] = (
                        reduced / dist.get_world_size()
                    ).item()

                record_metrics(
                    args,
                    loss_log.item(),
                    acc_log.item(),
                    reduced_loss_metrics,
                    optimizer_step,
                    total_steps,
                    tracker,
                    optimizer,
                    train_dataloader,
                    mode="train",
                )

            if dist.get_rank() == 0:
                elapsed = time.time() - last_time
                last_time = time.time()
                progress_bar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "ce": f"{loss_metrics['ce_loss'].item():.4f}",
                        "l1": f"{loss_metrics['l1_loss'].item():.4f}",
                        "acc": f"{accuracy.item():.4f}",
                        "optimizer_step": optimizer_step,
                        "iter_time": f"{elapsed:.2f}s",
                    }
                )

            if should_update and optimizer_step % args.save_interval == 0:
                save_checkpoint(
                    args,
                    epoch,
                    optimizer_step,
                    micro_step,
                    last_micro_step_in_epoch,
                    dflash_model,
                    draft_model,
                    optimizer,
                )
                last_saved_optimizer_step = optimizer_step

            if (
                should_update
                and args.stop_after_step is not None
                and optimizer_step >= args.stop_after_step
            ):
                print_on_rank0(
                    "Reached requested optimizer update " f"{args.stop_after_step}"
                )
                stop_training = True
                break

        if stop_training:
            break
        resume_micro_step_in_epoch = 0

    if training_performed and optimizer_step != last_saved_optimizer_step:
        checkpoint_epoch = last_epoch if stop_training else args.num_epochs
        checkpoint_micro_step_in_epoch = (
            last_micro_step_in_epoch if stop_training else 0
        )
        save_checkpoint(
            args,
            checkpoint_epoch,
            optimizer_step,
            micro_step,
            checkpoint_micro_step_in_epoch,
            dflash_model,
            draft_model,
            optimizer,
        )

    tracker.close()
    destroy_distributed()


if __name__ == "__main__":
    main()
