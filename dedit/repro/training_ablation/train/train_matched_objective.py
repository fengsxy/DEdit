#!/usr/bin/env python3
"""Train the matched four-cell 5L DFlash token-CE ablation."""

import argparse
import functools
import hashlib
import json
import logging
import math
import os
import shutil
import time
import warnings
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate.utils import set_seed
from datasets import load_dataset
from safetensors.torch import load_file
from torch.distributed.fsdp import BackwardPrefetch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer

from checkpoint_dflash import DFlashDraftModel
from matched_objective import MatchedObjectiveTrainingModel
from specforge.args import SGLangBackendArgs, TrackerArgs
from specforge.data import build_eagle3_dataset, prepare_dp_dataloaders
from specforge.distributed import destroy_distributed, get_dp_group, init_distributed
from specforge.modeling.target.dflash_target_model import get_dflash_target_model
from specforge.modeling.target.target_utils import TargetEmbeddingsAndHead
from specforge.optimizer import BF16Optimizer
from specforge.tracker import create_tracker
from specforge.utils import get_last_checkpoint, get_local_device, print_on_rank0
from specforge.utils import print_with_rank


def parse_args():
    parser = argparse.ArgumentParser()

    model = parser.add_argument_group("model")
    model.add_argument(
        "--mode",
        choices=[
            "t2t_only",
            "joint_fixed",
            "gt_t2t_only",
            "gt_joint_fixed",
        ],
        required=True,
    )
    model.add_argument("--target-model-path", required=True)
    model.add_argument(
        "--target-model-backend",
        choices=["sglang", "hf"],
        default="sglang",
    )
    model.add_argument("--proposal-model-path", required=True)
    model.add_argument("--draft-config-path", required=True)
    model.add_argument("--trainable-init-path", required=True)
    model.add_argument(
        "--attention-backend",
        choices=["eager", "sdpa", "flex_attention"],
        default="sdpa",
    )
    model.add_argument("--num-anchors", type=int, default=256)
    model.add_argument("--block-size", type=int, default=16)
    model.add_argument("--loss-decay-gamma", type=float, default=7.0)
    model.add_argument("--anchor-seed", type=int, default=314159)
    model.add_argument("--gt-preserve-threshold", type=float, default=0.5)
    model.add_argument("--embedding-key", default=None)
    model.add_argument("--lm-head-key", default=None)
    model.add_argument("--trust-remote-code", action="store_true")

    dataset = parser.add_argument_group("dataset")
    dataset.add_argument("--train-data-path", required=True)
    dataset.add_argument("--chat-template", default="qwen")
    dataset.add_argument("--is-preformatted", action="store_true")
    dataset.add_argument("--dataloader-num-workers", type=int, default=8)
    dataset.add_argument(
        "--build-dataset-num-proc",
        type=int,
        default=int(os.environ.get("SPECFORGE_DATA_NUM_PROC", 8)),
    )

    training = parser.add_argument_group("training")
    training.add_argument("--num-epochs", type=int, default=6)
    training.add_argument("--max-steps", type=int, default=0)
    training.add_argument("--expected-total-steps", type=int, required=True)
    training.add_argument("--expected-world-size", type=int, default=8)
    training.add_argument("--expected-global-batch", type=int, default=8)
    training.add_argument("--batch-size", type=int, default=1)
    training.add_argument("--accumulation-steps", type=int, default=1)
    training.add_argument("--learning-rate", type=float, default=6e-4)
    training.add_argument("--max-length", type=int, default=2048)
    training.add_argument("--warmup-ratio", type=float, default=0.04)
    training.add_argument("--max-grad-norm", type=float, default=1.0)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--resume", action="store_true")

    output = parser.add_argument_group("output")
    output.add_argument("--output-dir", required=True)
    output.add_argument("--cache-dir", default="./cache")
    output.add_argument("--log-interval", type=int, default=10)
    output.add_argument("--save-steps", required=True)

    distributed = parser.add_argument_group("distributed")
    distributed.add_argument("--tp-size", type=int, default=1)
    distributed.add_argument("--dist-timeout", type=int, default=30)

    TrackerArgs.add_args(parser.add_argument_group("tracker"))
    SGLangBackendArgs.add_args(parser.add_argument_group("sglang backend"))
    return parser.parse_args()


def parse_save_steps(raw_value):
    values = {
        int(value.strip())
        for value in raw_value.split(",")
        if value.strip()
    }
    if not values or min(values) <= 0:
        raise ValueError("--save-steps must contain positive integers")
    return values


def checkpoint_file(path):
    path = Path(path)
    if path.is_file():
        return path
    candidate = path / "model.safetensors"
    if not candidate.is_file():
        raise FileNotFoundError(f"model.safetensors not found under {path}")
    return candidate


def load_draft(config_path, init_path, attention_backend, device):
    config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)
    config._attn_implementation = attention_backend
    model = DFlashDraftModel(config)
    state_dict = load_file(str(checkpoint_file(init_path)), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    return model.to(device=device, dtype=torch.bfloat16)


def build_models(args):
    device = get_local_device()
    target_kwargs = {}
    if args.target_model_backend == "sglang":
        target_kwargs = SGLangBackendArgs.from_args(args).to_kwargs()

    print_on_rank0(
        f"Loading target {args.target_model_path} via "
        f"{args.target_model_backend}"
    )
    target_model = get_dflash_target_model(
        pretrained_model_name_or_path=args.target_model_path,
        backend=args.target_model_backend,
        torch_dtype=torch.bfloat16,
        device=device.type if args.target_model_backend == "hf" else None,
        trust_remote_code=args.trust_remote_code,
        **target_kwargs,
    )

    print_on_rank0(
        f"Loading frozen proposal model from {args.proposal_model_path}"
    )
    proposal = load_draft(
        args.draft_config_path,
        args.proposal_model_path,
        args.attention_backend,
        device,
    ).eval()
    proposal.requires_grad_(False)

    print_on_rank0(
        f"Loading trainable step-0 state from {args.trainable_init_path}"
    )
    trainable = load_draft(
        args.draft_config_path,
        args.trainable_init_path,
        args.attention_backend,
        device,
    )
    if list(proposal.target_layer_ids) != list(trainable.target_layer_ids):
        raise RuntimeError(
            f"target layers differ: proposal={proposal.target_layer_ids}, "
            f"trainable={trainable.target_layer_ids}"
        )
    if int(trainable.block_size) != int(proposal.block_size):
        raise RuntimeError("proposal/trainable block-size mismatch")
    if int(trainable.block_size) != int(args.block_size):
        raise RuntimeError(
            f"configured block size {args.block_size} != "
            f"model block size {trainable.block_size}"
        )
    target_model.set_capture_layers(trainable.target_layer_ids)
    print_on_rank0(
        f"Trainable parameters: "
        f"{sum(parameter.numel() for parameter in trainable.parameters()):,}; "
        f"frozen proposal parameters: "
        f"{sum(parameter.numel() for parameter in proposal.parameters()):,}"
    )
    return target_model, proposal, trainable


def build_dataloader(args, tokenizer):
    cache_text = (
        f"{args.train_data_path}-{args.max_length}-"
        f"{args.chat_template}-{args.target_model_path}"
    )
    cache_key = hashlib.md5(cache_text.encode("utf-8")).hexdigest()
    dataset = load_dataset("json", data_files=args.train_data_path)["train"]
    dataset = build_eagle3_dataset(
        dataset=dataset,
        tokenizer=tokenizer,
        chat_template=args.chat_template,
        max_length=args.max_length,
        is_preformatted=args.is_preformatted,
        cache_dir=os.path.join(args.cache_dir, "processed_dataset"),
        cache_key=cache_key,
        num_proc=args.build_dataset_num_proc,
    )
    original_size = len(dataset)
    dataset = dataset.filter(
        lambda row: row["loss_mask"].sum() >= 2 * args.block_size
    )
    print_on_rank0(
        f"Filtered train dataset: {original_size} -> {len(dataset)} samples"
    )
    return prepare_dp_dataloaders(
        dataset,
        args.batch_size,
        num_workers=args.dataloader_num_workers,
        shuffle=True,
        process_group=get_dp_group(),
    )


def save_checkpoint(
    args,
    completed_epoch,
    global_step,
    wrapped_model,
    trainable_model,
    optimizer,
):
    save_dir = (
        Path(args.output_dir)
        / f"epoch_{completed_epoch}_step_{global_step}"
    )
    if dist.get_rank() == 0:
        save_dir.mkdir(parents=True, exist_ok=False)
    dist.barrier()

    with FSDP.state_dict_type(wrapped_model, StateDictType.FULL_STATE_DICT):
        state_dict = wrapped_model.state_dict()
    trainable_state = {
        key.replace("trainable_model.", "", 1): value
        for key, value in state_dict.items()
        if key.startswith("trainable_model.")
    }
    expected_keys = set(trainable_model.state_dict())
    if set(trainable_state) != expected_keys:
        missing = sorted(expected_keys - set(trainable_state))[:10]
        extra = sorted(set(trainable_state) - expected_keys)[:10]
        raise RuntimeError(
            f"checkpoint key mismatch missing={missing} extra={extra}"
        )

    if dist.get_rank() == 0:
        torch.save(
            {
                "completed_epoch": completed_epoch,
                "global_step": global_step,
                "mode": args.mode,
                "args": args,
                "trainable_parameter_names": [
                    name
                    for name, parameter in trainable_model.named_parameters()
                    if parameter.requires_grad
                ],
                **optimizer.state_dict(),
            },
            save_dir / "training_state.pt",
        )
        trainable_model.save_pretrained(
            save_dir, state_dict=trainable_state
        )
        modeling_source = Path(__file__).with_name("checkpoint_dflash.py")
        shutil.copy2(modeling_source, save_dir / "dflash.py")
        print_on_rank0(f"Saved checkpoint to {save_dir}")
    dist.barrier()


def log_metrics(
    args,
    values,
    checksums,
    global_step,
    tracker,
    optimizer,
):
    names = (
        "total_loss",
        "m2t_loss",
        "t2t_loss",
        "m2t_accuracy",
        "t2t_accuracy",
        "proposal_accuracy",
        "change_rate",
        "gt_fill_rate",
        "gt_overwrite_rate",
    )
    metrics = {
        f"train/{name}": value for name, value in zip(names, values)
    }
    metrics["train/lr"] = optimizer.get_learning_rate()
    record = {
        "mode": args.mode,
        "global_step": global_step,
        **metrics,
        "trajectory": {
            "input_checksum": int(checksums[0]),
            "anchor_checksum": int(checksums[1]),
            "proposal_checksum": int(checksums[2]),
            "confidence_checksum": int(checksums[3]),
            "gt_canvas_checksum": int(checksums[4]),
        },
    }
    if dist.get_rank() == 0:
        trajectory_path = Path(args.output_dir) / "trajectory.jsonl"
        with trajectory_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        print(
            f"Train - Mode={args.mode} Step={global_step}: "
            f"TotalLoss={metrics['train/total_loss']:.4f}, "
            f"M2TLoss={metrics['train/m2t_loss']:.4f}, "
            f"T2TLoss={metrics['train/t2t_loss']:.4f}, "
            f"M2TAcc={metrics['train/m2t_accuracy']:.4f}, "
            f"T2TAcc={metrics['train/t2t_accuracy']:.4f}, "
            f"ProposalAcc={metrics['train/proposal_accuracy']:.4f}, "
            f"ChangeRate={metrics['train/change_rate']:.4f}, "
            f"GTFillRate={metrics['train/gt_fill_rate']:.4f}, "
            f"GTOverwriteRate={metrics['train/gt_overwrite_rate']:.4f}, "
            f"LR={metrics['train/lr']:.6g}, "
            f"Trajectory=(input={checksums[0]},anchor={checksums[1]},"
            f"proposal={checksums[2]},confidence={checksums[3]},"
            f"gt_canvas={checksums[4]})",
            flush=True,
        )
    tracker.log(metrics, step=global_step)


def main():
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )
    warnings.filterwarnings(
        "ignore",
        "The .grad attribute of a Tensor that is not a leaf Tensor",
    )
    args = parse_args()
    if args.accumulation_steps != 1:
        raise ValueError("the frozen protocol requires accumulation_steps=1")
    save_steps = parse_save_steps(args.save_steps)

    set_seed(args.seed)
    init_distributed(timeout=args.dist_timeout, tp_size=args.tp_size)
    print_with_rank("Initialized distributed")
    world_size = dist.get_world_size()
    global_batch = (
        world_size * args.batch_size * args.accumulation_steps
    )
    if world_size != args.expected_world_size:
        raise RuntimeError(
            f"world size {world_size} != expected {args.expected_world_size}"
        )
    if global_batch != args.expected_global_batch:
        raise RuntimeError(
            f"global batch {global_batch} != "
            f"expected {args.expected_global_batch}"
        )

    last_checkpoint = None
    resume_state = None
    if args.resume and os.path.isdir(args.output_dir):
        last_checkpoint, _ = get_last_checkpoint(args.output_dir)
        if last_checkpoint:
            args.trainable_init_path = last_checkpoint
            resume_state = torch.load(
                Path(last_checkpoint) / "training_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            if resume_state["mode"] != args.mode:
                raise RuntimeError(
                    f"resume mode {resume_state['mode']} != {args.mode}"
                )
            print_on_rank0(f"Resuming from {last_checkpoint}")

    target_model, proposal_model, trainable_model = build_models(args)
    tokenizer = AutoTokenizer.from_pretrained(
        args.target_model_path, local_files_only=True
    )
    if int(trainable_model.mask_token_id) != int(
        proposal_model.mask_token_id
    ):
        raise RuntimeError("proposal/trainable mask-token mismatch")

    train_dataloader = build_dataloader(args, tokenizer)
    steps_per_epoch = math.ceil(
        len(train_dataloader) / args.accumulation_steps
    )
    available_steps = args.num_epochs * steps_per_epoch
    total_steps = (
        min(available_steps, args.max_steps)
        if args.max_steps > 0
        else available_steps
    )
    if total_steps != args.expected_total_steps:
        raise RuntimeError(
            f"total steps {total_steps} != "
            f"expected {args.expected_total_steps}; "
            f"steps_per_epoch={steps_per_epoch}"
        )
    if max(save_steps) > total_steps:
        raise RuntimeError("a save step exceeds total training steps")
    if any(step % steps_per_epoch != 0 for step in save_steps):
        raise RuntimeError(
            "all frozen gate checkpoints must be exact epoch boundaries"
        )
    print_on_rank0(
        f"Training plan: mode={args.mode}, "
        f"steps_per_epoch={steps_per_epoch}, total_steps={total_steps}, "
        f"save_steps={sorted(save_steps)}"
    )

    device = get_local_device()
    target_components = TargetEmbeddingsAndHead.from_pretrained(
        args.target_model_path,
        embed_key=args.embedding_key,
        lm_head_key=args.lm_head_key,
        device=device.type,
        trust_remote_code=args.trust_remote_code,
    )
    model = MatchedObjectiveTrainingModel(
        proposal_model=proposal_model,
        trainable_model=trainable_model,
        target_lm_head=target_components.lm_head,
        target_embed_tokens=target_components.embed_tokens,
        mask_token_id=trainable_model.mask_token_id,
        mode=args.mode,
        num_anchors=args.num_anchors,
        loss_decay_gamma=args.loss_decay_gamma,
        anchor_seed=args.anchor_seed,
        gt_preserve_threshold=args.gt_preserve_threshold,
    )

    block_names = set(trainable_model._no_split_modules or [])
    block_classes = {
        type(module)
        for module in model.modules()
        if type(module).__name__ in block_names
    }
    fsdp_kwargs = {
        "use_orig_params": True,
        "forward_prefetch": True,
        "backward_prefetch": BackwardPrefetch.BACKWARD_PRE,
        "limit_all_gathers": True,
        "mixed_precision": MixedPrecision(
            param_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        ),
        "sharding_strategy": ShardingStrategy.SHARD_GRAD_OP,
    }
    if block_classes:
        fsdp_kwargs["auto_wrap_policy"] = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=block_classes,
        )
    model = FSDP(model, **fsdp_kwargs)
    print_with_rank("Initialized trainable-model-only FSDP")

    optimizer = BF16Optimizer(
        trainable_model,
        lr=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        warmup_ratio=args.warmup_ratio,
        total_steps=total_steps,
    )
    start_epoch = 0
    global_step = 0
    if resume_state is not None:
        optimizer.load_state_dict(resume_state)
        start_epoch = int(resume_state["completed_epoch"])
        global_step = int(resume_state["global_step"])
        if global_step != start_epoch * steps_per_epoch:
            raise RuntimeError(
                "resume checkpoint is not an exact epoch boundary"
            )
        print_on_rank0(
            f"Restored optimizer at completed_epoch={start_epoch}, "
            f"step={global_step}"
        )

    tracker = create_tracker(args, args.output_dir)
    last_time = time.time()
    last_saved_step = global_step if global_step in save_steps else None

    for epoch in range(start_epoch, args.num_epochs):
        if global_step >= total_steps:
            break
        train_dataloader.sampler.set_epoch(epoch)
        trainable_model.train()
        proposal_model.eval()
        iterator = (
            tqdm(train_dataloader, desc=f"Training Epoch {epoch}", leave=True)
            if dist.get_rank() == 0
            else train_dataloader
        )
        for data in iterator:
            if global_step >= total_steps:
                break
            global_step += 1
            input_ids = data["input_ids"].to(device, non_blocking=True)
            attention_mask = data["attention_mask"].to(
                device, non_blocking=True
            )
            loss_mask = data["loss_mask"].to(device, non_blocking=True)
            target_output = target_model.generate_dflash_data(
                input_ids, attention_mask, loss_mask
            )
            hidden_states = target_output.hidden_states.to(
                device, non_blocking=True
            )
            outputs = model(
                input_ids=input_ids,
                hidden_states=hidden_states,
                loss_mask=loss_mask,
                global_step=global_step,
                rank=dist.get_rank(),
            )
            (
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
            ) = outputs
            total_loss.backward()
            optimizer.step()

            if global_step % args.log_interval == 0:
                values = torch.stack(
                    [
                        total_loss.detach(),
                        m2t_loss.detach(),
                        t2t_loss.detach(),
                        m2t_accuracy.detach(),
                        t2t_accuracy.detach(),
                        proposal_accuracy.detach(),
                        change_rate.detach(),
                        gt_fill_rate.detach(),
                        gt_overwrite_rate.detach(),
                    ]
                )
                dist.all_reduce(values)
                values /= world_size
                aggregate_checksums = checksums.detach().clone()
                dist.all_reduce(aggregate_checksums)
                log_metrics(
                    args,
                    values.tolist(),
                    aggregate_checksums.tolist(),
                    global_step,
                    tracker,
                    optimizer,
                )

            if dist.get_rank() == 0:
                elapsed = time.time() - last_time
                last_time = time.time()
                iterator.set_postfix(
                    total=f"{total_loss.item():.4f}",
                    m2t=f"{m2t_loss.item():.4f}",
                    t2t=f"{t2t_loss.item():.4f}",
                    iter_time=f"{elapsed:.2f}s",
                )

            if global_step in save_steps:
                completed_epoch = global_step // steps_per_epoch
                save_checkpoint(
                    args,
                    completed_epoch,
                    global_step,
                    model,
                    trainable_model,
                    optimizer,
                )
                last_saved_step = global_step

    if global_step != total_steps:
        raise RuntimeError(
            f"training stopped at {global_step}, expected {total_steps}"
        )
    if total_steps not in save_steps or last_saved_step != total_steps:
        completed_epoch = global_step // steps_per_epoch
        save_checkpoint(
            args,
            completed_epoch,
            global_step,
            model,
            trainable_model,
            optimizer,
        )
    tracker.close()
    destroy_distributed()


if __name__ == "__main__":
    main()
