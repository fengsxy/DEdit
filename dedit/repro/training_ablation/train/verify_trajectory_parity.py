#!/usr/bin/env python3
"""Verify four-mode CE trajectory parity and dynamics logging."""

import argparse
import json
import math
from pathlib import Path


MODES = (
    "t2t_only",
    "joint_fixed",
    "gt_t2t_only",
    "gt_joint_fixed",
)
COMMON_TRAJECTORY_FIELDS = (
    "input_checksum",
    "anchor_checksum",
    "proposal_checksum",
    "confidence_checksum",
)


def load_rows(path, expected_mode):
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    steps = [int(row["global_step"]) for row in rows]
    if len(steps) != len(set(steps)):
        raise RuntimeError(f"{path}: duplicate trajectory steps")
    if any(row["mode"] != expected_mode for row in rows):
        raise RuntimeError(f"{path}: mode mismatch for {expected_mode}")
    return {int(row["global_step"]): row for row in rows}


def assert_close(actual, expected, label, tolerance=2e-5):
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise RuntimeError(f"{label}: {actual} != {expected}")


def verify_ce_identity(row, mode, step):
    total = row["train/total_loss"]
    m2t = row["train/m2t_loss"]
    t2t = row["train/t2t_loss"]
    assert_close(total, m2t + t2t, f"{mode} step {step} CE total")
    if not math.isfinite(total) or not math.isfinite(t2t) or t2t <= 0:
        raise RuntimeError(f"{mode} step {step}: invalid CE losses")
    is_joint = mode in {"joint_fixed", "gt_joint_fixed"}
    if is_joint and m2t <= 0:
        raise RuntimeError(f"{mode} step {step}: missing M2T CE")
    if not is_joint and m2t != 0:
        raise RuntimeError(f"{mode} step {step}: M2T CE must be zero")


def main():
    parser = argparse.ArgumentParser()
    for mode in MODES:
        parser.add_argument(f"--{mode.replace('_', '-')}", required=True)
    parser.add_argument("--expected-steps", required=True)
    args = parser.parse_args()

    expected_steps = [
        int(value) for value in args.expected_steps.split(",") if value.strip()
    ]
    rows_by_mode = {
        mode: load_rows(getattr(args, mode), mode) for mode in MODES
    }
    for mode, rows in rows_by_mode.items():
        if sorted(rows) != sorted(expected_steps):
            raise RuntimeError(
                f"{mode}: steps {sorted(rows)} != {sorted(expected_steps)}"
            )

    for step in expected_steps:
        rows = {mode: rows_by_mode[mode][step] for mode in MODES}
        for mode, row in rows.items():
            verify_ce_identity(row, mode, step)

        reference = rows["t2t_only"]
        for mode, row in rows.items():
            for field in COMMON_TRAJECTORY_FIELDS:
                if row["trajectory"][field] != reference["trajectory"][field]:
                    raise RuntimeError(
                        f"step {step}: {field} differs for {mode}"
                    )
            if row["train/lr"] != reference["train/lr"]:
                raise RuntimeError(f"step {step}: LR differs for {mode}")

        raw_t2t = rows["t2t_only"]
        raw_joint = rows["joint_fixed"]
        gt_t2t = rows["gt_t2t_only"]
        gt_joint = rows["gt_joint_fixed"]
        if (
            raw_t2t["trajectory"]["gt_canvas_checksum"]
            != raw_joint["trajectory"]["gt_canvas_checksum"]
        ):
            raise RuntimeError(f"step {step}: raw canvas differs within pair")
        if (
            gt_t2t["trajectory"]["gt_canvas_checksum"]
            != gt_joint["trajectory"]["gt_canvas_checksum"]
        ):
            raise RuntimeError(f"step {step}: GT canvas differs within pair")
        if (
            raw_t2t["trajectory"]["gt_canvas_checksum"]
            == gt_t2t["trajectory"]["gt_canvas_checksum"]
        ):
            raise RuntimeError(f"step {step}: raw and GT canvases are identical")

        if step == min(expected_steps):
            assert_close(
                raw_t2t["train/t2t_loss"],
                raw_joint["train/t2t_loss"],
                f"step {step} raw initial T2T CE",
            )
            assert_close(
                gt_t2t["train/t2t_loss"],
                gt_joint["train/t2t_loss"],
                f"step {step} GT initial T2T CE",
            )
            assert_close(
                raw_joint["train/m2t_loss"],
                gt_joint["train/m2t_loss"],
                f"step {step} common initial M2T CE",
            )

        for mode in ("t2t_only", "joint_fixed"):
            if rows[mode]["train/gt_fill_rate"] != 0:
                raise RuntimeError(f"step {step}: raw mode has GT fill")
            if rows[mode]["train/gt_overwrite_rate"] != 0:
                raise RuntimeError(f"step {step}: raw mode has GT overwrite")
        for left, right, metric in (
            (gt_t2t, gt_joint, "train/gt_fill_rate"),
            (gt_t2t, gt_joint, "train/gt_overwrite_rate"),
        ):
            assert_close(left[metric], right[metric], f"step {step} {metric}")
        for mode in ("gt_t2t_only", "gt_joint_fixed"):
            fill = rows[mode]["train/gt_fill_rate"]
            overwrite = rows[mode]["train/gt_overwrite_rate"]
            if not 0 < fill <= 1:
                raise RuntimeError(f"step {step}: invalid GT fill for {mode}")
            if not 0 <= overwrite <= fill:
                raise RuntimeError(
                    f"step {step}: invalid GT overwrite for {mode}"
                )

    print(
        json.dumps(
            {
                "verified_modes": list(MODES),
                "verified_steps": expected_steps,
                "objective": "pure weighted token cross-entropy",
                "common_trajectory_fields": list(COMMON_TRAJECTORY_FIELDS),
                "pairwise_canvas_parity": True,
                "raw_vs_gt_canvas_difference": True,
                "initial_loss_parity": True,
                "dynamics_logging_verified": {
                    "mode": "gt_joint_fixed",
                    "fields": [
                        "train/gt_fill_rate",
                        "train/gt_overwrite_rate",
                    ],
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
