"""Pure helpers for optimizer-update and resume-step semantics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class TrainingProgress:
    epoch: int
    optimizer_step: int
    micro_step: int
    micro_step_in_epoch: int


def require_matching_block_size(config_block_size: int, cli_block_size: int) -> int:
    configured = int(config_block_size)
    requested = int(cli_block_size)
    if configured != requested:
        raise ValueError(
            "draft config and CLI block size must match exactly: "
            f"{configured} != {requested}"
        )
    return configured


def _validate_shape(dataloader_length: int, accumulation_steps: int) -> None:
    if dataloader_length <= 0:
        raise ValueError("dataloader_length must be positive")
    if accumulation_steps <= 0:
        raise ValueError("accumulation_steps must be positive")


def planned_optimizer_steps(
    dataloader_length: int,
    num_epochs: int,
    accumulation_steps: int,
) -> int:
    _validate_shape(dataloader_length, accumulation_steps)
    if num_epochs <= 0:
        raise ValueError("num_epochs must be positive")
    return num_epochs * math.ceil(dataloader_length / accumulation_steps)


def accumulation_group_size(
    step_in_epoch: int,
    dataloader_length: int,
    accumulation_steps: int,
) -> int:
    _validate_shape(dataloader_length, accumulation_steps)
    if not 0 <= step_in_epoch < dataloader_length:
        raise ValueError("step_in_epoch is outside the dataloader")
    group_start = (step_in_epoch // accumulation_steps) * accumulation_steps
    return min(accumulation_steps, dataloader_length - group_start)


def optimizer_update_due(
    step_in_epoch: int,
    dataloader_length: int,
    accumulation_steps: int,
) -> bool:
    group_size = accumulation_group_size(
        step_in_epoch, dataloader_length, accumulation_steps
    )
    group_start = (step_in_epoch // accumulation_steps) * accumulation_steps
    return step_in_epoch + 1 == group_start + group_size


def restore_training_progress(
    state: Mapping[str, object],
    dataloader_length: int,
    accumulation_steps: int,
) -> TrainingProgress:
    """Restore a checkpoint saved only at an optimizer-update boundary."""

    _validate_shape(dataloader_length, accumulation_steps)
    epoch = int(state["epoch"])
    if epoch < 0:
        raise ValueError("checkpoint epoch must be non-negative")

    if "optimizer_step" in state:
        missing = {
            field
            for field in ("micro_step", "micro_step_in_epoch")
            if field not in state
        }
        if missing:
            raise ValueError(
                "checkpoint has optimizer_step but lacks " + ", ".join(sorted(missing))
            )
        optimizer_step = int(state["optimizer_step"])
        micro_step = int(state["micro_step"])
        micro_step_in_epoch = int(state["micro_step_in_epoch"])
        if "global_step" in state and int(state["global_step"]) != optimizer_step:
            raise ValueError("checkpoint global_step is not an optimizer update count")
    else:
        if accumulation_steps != 1:
            raise ValueError(
                "legacy checkpoints without optimizer_step can only resume with "
                "accumulation_steps=1"
            )
        optimizer_step = int(state["global_step"])
        micro_step = optimizer_step
        micro_step_in_epoch = micro_step - epoch * dataloader_length

    if optimizer_step < 0 or micro_step < 0:
        raise ValueError("checkpoint steps must be non-negative")
    if not 0 <= micro_step_in_epoch <= dataloader_length:
        raise ValueError("checkpoint micro_step_in_epoch is outside the dataloader")
    if micro_step_in_epoch == dataloader_length:
        epoch += 1
        micro_step_in_epoch = 0
    if micro_step_in_epoch % accumulation_steps != 0:
        raise ValueError("checkpoint was not saved at an optimizer-update boundary")

    steps_per_epoch = math.ceil(dataloader_length / accumulation_steps)
    expected_optimizer_step = (
        epoch * steps_per_epoch + micro_step_in_epoch // accumulation_steps
    )
    expected_micro_step = epoch * dataloader_length + micro_step_in_epoch
    if optimizer_step != expected_optimizer_step:
        raise ValueError(
            "checkpoint optimizer_step is inconsistent with epoch/dataloader: "
            f"{optimizer_step} != {expected_optimizer_step}"
        )
    if micro_step != expected_micro_step:
        raise ValueError(
            "checkpoint micro_step is inconsistent with epoch/dataloader: "
            f"{micro_step} != {expected_micro_step}"
        )

    return TrainingProgress(
        epoch=epoch,
        optimizer_step=optimizer_step,
        micro_step=micro_step,
        micro_step_in_epoch=micro_step_in_epoch,
    )
