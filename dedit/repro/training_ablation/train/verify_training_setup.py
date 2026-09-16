#!/usr/bin/env python3
"""Verify provenance and the frozen 5L token-CE 2x2 contract."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path

from safetensors import safe_open


EXPECTED_PROPOSAL_FILES = {
    "model.safetensors": (
        "2c40ecbb74fee5f23614dd552a96f9313e6fddc27e8857b9868009b88ec492bb"
    ),
    "config.json": (
        "5f8d7b510c6aad8ebdbe5b1e272177234fffc080ecc552eb7cd5ede9d6dc0685"
    ),
    "dflash.py": (
        "0647322347399f302e2a8236cccfb6e837762915c1571a1f944d67bc8a4e7f2d"
    ),
}
EXPECTED_STEP0_SHA256 = (
    "b2b8c52e70c2525c0aaeddfa66ec6215f086236e3f62d349b8482b668db0a41a"
)
EXPECTED_TARGET_LAYERS = [1, 9, 17, 25, 33]
EXPECTED_TENSOR_COUNT = 58
EXPECTED_PARAMETER_COUNT = 537_427_200
MODES = [
    "t2t_only",
    "joint_fixed",
    "gt_t2t_only",
    "gt_joint_fixed",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_config(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    actual = {
        "architectures": payload["architectures"],
        "num_hidden_layers": payload["num_hidden_layers"],
        "block_size": payload["block_size"],
        "target_layer_ids": payload["dflash_config"]["target_layer_ids"],
    }
    expected = {
        "architectures": ["DFlashDraftModel"],
        "num_hidden_layers": 5,
        "block_size": 16,
        "target_layer_ids": EXPECTED_TARGET_LAYERS,
    }
    if actual != expected:
        raise RuntimeError(
            f"unexpected DFlash config: expected={expected}, actual={actual}"
        )
    return payload


def optimizer_first_arguments(script_path):
    tree = ast.parse(Path(script_path).read_text(encoding="utf-8"))
    arguments = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if isinstance(function, ast.Name) and function.id == "BF16Optimizer":
            if not node.args:
                raise RuntimeError("BF16Optimizer has no positional model")
            arguments.append(ast.unparse(node.args[0]))
    return arguments


def tensor_inventory(path):
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = sorted(handle.keys())
        parameters = sum(
            math.prod(handle.get_slice(key).get_shape()) for key in keys
        )
    return keys, parameters


def require_fragments(source, fragments, label):
    missing = [fragment for fragment in fragments if fragment not in source]
    if missing:
        raise RuntimeError(f"{label} fragments missing: {missing}")


def forbid_fragments(source, fragments, label):
    present = [fragment for fragment in fragments if fragment in source]
    if present:
        raise RuntimeError(f"{label} forbidden fragments present: {present}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposal-checkpoint", required=True)
    parser.add_argument("--trainable-init", required=True)
    parser.add_argument(
        "--trainable-init-sha256", default=EXPECTED_STEP0_SHA256
    )
    parser.add_argument("--draft-config", required=True)
    parser.add_argument("--gt-preserve-threshold", type=float, default=0.5)
    parser.add_argument(
        "--train-script",
        default=str(Path(__file__).with_name("train_matched_objective.py")),
    )
    args = parser.parse_args()
    if args.gt_preserve_threshold != 0.5:
        raise RuntimeError("frozen GT-Preserve threshold must be 0.5")

    proposal_dir = Path(args.proposal_checkpoint)
    actual_proposal = {
        name: sha256_file(proposal_dir / name)
        for name in EXPECTED_PROPOSAL_FILES
    }
    if actual_proposal != EXPECTED_PROPOSAL_FILES:
        raise RuntimeError(
            f"frozen proposal checkpoint mismatch: {actual_proposal}"
        )
    proposal_config = validate_config(proposal_dir / "config.json")
    draft_config = validate_config(args.draft_config)
    if proposal_config != draft_config:
        raise RuntimeError("proposal and bundle configs differ")

    init_dir = Path(args.trainable_init)
    init_path = init_dir / "model.safetensors"
    init_hash = sha256_file(init_path)
    if init_hash != args.trainable_init_sha256:
        raise RuntimeError(
            f"step-0 hash {init_hash} != {args.trainable_init_sha256}"
        )
    if init_hash != EXPECTED_STEP0_SHA256:
        raise RuntimeError("step-0 checkpoint is not the frozen fresh init")
    if init_hash == actual_proposal["model.safetensors"]:
        raise RuntimeError("step-0 checkpoint must not be trained proposal A")
    init_config = validate_config(init_dir / "config.json")
    if init_config != draft_config:
        raise RuntimeError("step-0 and bundle configs differ")
    if sha256_file(init_dir / "dflash.py") != EXPECTED_PROPOSAL_FILES["dflash.py"]:
        raise RuntimeError("step-0 modeling source mismatch")

    proposal_keys, proposal_parameters = tensor_inventory(
        proposal_dir / "model.safetensors"
    )
    init_keys, init_parameters = tensor_inventory(init_path)
    if proposal_keys != init_keys:
        raise RuntimeError("proposal and step-0 tensor keys differ")
    if len(init_keys) != EXPECTED_TENSOR_COUNT:
        raise RuntimeError(
            f"expected {EXPECTED_TENSOR_COUNT} tensors, got {len(init_keys)}"
        )
    if (
        proposal_parameters != EXPECTED_PARAMETER_COUNT
        or init_parameters != EXPECTED_PARAMETER_COUNT
    ):
        raise RuntimeError(
            "proposal/step-0 parameter count mismatch: "
            f"{proposal_parameters}/{init_parameters}"
        )

    metadata_path = init_dir / "FRESH_INIT.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_metadata = {
        "initialization": "standard_untrained_dflash_5l",
        "trained_steps": 0,
        "seed": 42,
        "dtype": "bfloat16",
        "initializer_range": 0.02,
        "model_sha256": init_hash,
        "model_tensor_count": EXPECTED_TENSOR_COUNT,
        "model_parameter_count": EXPECTED_PARAMETER_COUNT,
        "modeling_source_sha256": EXPECTED_PROPOSAL_FILES["dflash.py"],
    }
    actual_metadata = {
        key: metadata[key] for key in expected_metadata
    }
    if actual_metadata != expected_metadata:
        raise RuntimeError(
            f"invalid FRESH_INIT metadata: {actual_metadata}"
        )
    expected_init_config = {
        "sha256": EXPECTED_PROPOSAL_FILES["config.json"],
        "block_size": 16,
        "num_hidden_layers": 5,
        "target_layer_ids": EXPECTED_TARGET_LAYERS,
    }
    actual_init_config = {
        key: metadata["config"][key] for key in expected_init_config
    }
    if actual_init_config != expected_init_config:
        raise RuntimeError(
            f"invalid FRESH_INIT config metadata: {actual_init_config}"
        )

    optimizer_arguments = optimizer_first_arguments(args.train_script)
    if optimizer_arguments != ["trainable_model"]:
        raise RuntimeError(
            "optimizer must be constructed exactly once from "
            f"trainable_model; got {optimizer_arguments}"
        )

    objective_source = (
        Path(args.train_script).with_name("matched_objective.py")
        .read_text(encoding="utf-8")
    )
    require_fragments(
        objective_source,
        [
            "def build_raw_canvas(",
            "def build_gt_preserve_canvas(",
            "uses_gt_preserve = self.mode.startswith",
            'if self.mode in {"joint_fixed", "gt_joint_fixed"}:',
            "total_loss = t2t_loss + m2t_loss",
            "quantized_confidence = torch.round(",
            *[f'"{mode}"' for mode in MODES],
        ],
        "token-CE objective",
    )
    forbid_fragments(
        objective_source,
        ["probability_l1", "l1_alpha", "teacher_last_hidden_states"],
        "token-CE objective",
    )

    train_source = Path(args.train_script).read_text(encoding="utf-8")
    require_fragments(
        train_source,
        [
            "target_output.hidden_states",
            '"gt_fill_rate"',
            '"gt_overwrite_rate"',
            '"trajectory.jsonl"',
        ],
        "training",
    )
    forbid_fragments(
        train_source,
        ["target_output.last_hidden_states", "l1_alpha"],
        "training",
    )

    print(
        json.dumps(
            {
                "proposal_hashes": actual_proposal,
                "step0_model_sha256": init_hash,
                "step0_tensor_count": len(init_keys),
                "parameter_count": init_parameters,
                "optimizer_model": optimizer_arguments[0],
                "modes": MODES,
                "objective": "pure weighted token cross-entropy",
                "gt_preserve_threshold": args.gt_preserve_threshold,
                "gt_preserve_high_conf_fill": "ground_truth",
                "gt_preserve_low_conf_fill": "frozen_A_argmax",
                "loss_scope": "all_valid_non_anchor",
                "trajectory_log": "trajectory.jsonl every 10 full-run steps",
                "dynamics_fields": [
                    "train/gt_fill_rate",
                    "train/gt_overwrite_rate",
                ],
                "block_size": draft_config["block_size"],
                "target_layer_ids": EXPECTED_TARGET_LAYERS,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
