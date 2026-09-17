"""Tests for optimizer-update counting and checkpoint resume semantics."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "specforge/training_steps.py"
SPEC = importlib.util.spec_from_file_location("training_steps", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
training_steps = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = training_steps
SPEC.loader.exec_module(training_steps)


def test_partial_accumulation_group_still_updates_once() -> None:
    updates = [
        index for index in range(5) if training_steps.optimizer_update_due(index, 5, 2)
    ]
    divisors = [
        training_steps.accumulation_group_size(index, 5, 2) for index in range(5)
    ]
    assert updates == [1, 3, 4]
    assert divisors == [2, 2, 2, 2, 1]
    assert training_steps.planned_optimizer_steps(5, 3, 2) == 9


def test_block_size_mismatch_is_fail_closed() -> None:
    assert training_steps.require_matching_block_size(16, 16) == 16
    with pytest.raises(ValueError, match="must match exactly"):
        training_steps.require_matching_block_size(32, 16)


def test_resume_uses_optimizer_and_micro_steps_separately() -> None:
    progress = training_steps.restore_training_progress(
        {
            "epoch": 0,
            "optimizer_step": 2,
            "global_step": 2,
            "micro_step": 4,
            "micro_step_in_epoch": 4,
        },
        dataloader_length=5,
        accumulation_steps=2,
    )
    assert progress.optimizer_step == 2
    assert progress.micro_step == 4
    assert progress.epoch == 0
    assert progress.micro_step_in_epoch == 4


def test_epoch_end_checkpoint_normalizes_to_next_epoch() -> None:
    progress = training_steps.restore_training_progress(
        {
            "epoch": 0,
            "optimizer_step": 3,
            "global_step": 3,
            "micro_step": 5,
            "micro_step_in_epoch": 5,
        },
        dataloader_length=5,
        accumulation_steps=2,
    )
    assert progress.epoch == 1
    assert progress.micro_step_in_epoch == 0


def test_legacy_microbatch_step_checkpoint_fails_with_accumulation() -> None:
    with pytest.raises(ValueError, match="legacy checkpoints"):
        training_steps.restore_training_progress(
            {"epoch": 0, "global_step": 2},
            dataloader_length=5,
            accumulation_steps=2,
        )
