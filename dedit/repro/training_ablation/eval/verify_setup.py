#!/usr/bin/env python3
"""Validate one 5L CE cell before smoke or full evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open


HERE = Path(__file__).resolve().parent
TARGET_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
TARGET = Path(
    "/fsx/yuglongx/.cache/huggingface/hub/"
    "models--Qwen--Qwen3-4B/snapshots"
) / TARGET_REVISION
CONFIG_SHA256 = (
    "5f8d7b510c6aad8ebdbe5b1e272177"
    "234fffc080ecc552eb7cd5ede9d6dc0685"
)
EXPECTED_LAYERS = 5
EXPECTED_PARAMS = 537_427_200
EXPECTED_TENSORS = 58
FULL_COUNTS = {
    "gsm8k": (1319, 1319),
    "math500": (500, 500),
    "aime25": (30, 30),
    "humaneval": (164, 164),
    "mbpp": (257, 257),
    "livecodebench": (1055, 1055),
    "mt-bench": (80, 160),
}
FULL_PROMPT_HASHES = {
    "gsm8k": "60adcd1156e4aff2b97aaf8f9c4b02eb4b0d8cd6a18bbcf8e72f8925d3cee667",
    "math500": "3350795ed2a13eebd4633192eaffb1432fb3d9bc63268b1d2b2fc3f85541b590",
    "aime25": "2d073a46f33421d138bec5e0bb889a2d849dde4361e0e8071c793a6dae73da85",
    "humaneval": "64a7a0c5c0fc6f1de8cb8855d750440d405a7bc627a87f20ecc4298cb21af9c0",
    "mbpp": "070d30330ae5a4a10f1e8b49757f5644f3a899f346759d21c73bdb34048bc9d9",
    "livecodebench": "dfc3d566be3af1a9aa70e910cdb4d82863ff2c686746c0fc38b2d11d0e6d699c",
    "mt-bench": "2d424b172cf7501e0c5e12c4879b2da8bff0e49675b83305f98c023cc7ef0f8a",
}
BASELINE_ROOT = Path(
    "/fsx/yuglongx/SpecForge/outputs/"
    "gt_preserve_3l_probability_l1_800k_full_cg_20260815_v1/full"
)
BASELINE_HASHES = {
    "gsm8k": "e44be43305801ca8193f2fed9e2fcd35a852f87bb1d9e941853c2bf72770734c",
    "math500": "10d37dddfd6168b20bb9e30dd4217ea4cf82ea76ae872e26bb5e6d24d6e9901e",
    "aime25": "6e54595e78934c264bc244aed6e58b31ff151fa37129c12199c3cb9321b1f32a",
    "humaneval": "152a943e066e5c0e8ae9e5c79f58188e85bd344b8de429f820b4cf065aa3dc3a",
    "mbpp": "70d2a8750cd5cd83a0c9fffdaa91485da01cba19d4c828b37938afeb9a9b609d",
    "livecodebench": "47a33f477d82a30036f084521996b5ed034161d8b094fce3a3624ebd29683c68",
    "mt-bench": "3bab64f759d211ab1f130fe0fe09bbfa5ccc13bea4bc173003fcaef3216eafa4",
}
EXPECTED_METHODS = {
    "m2ce_full": ("gt_joint_fixed", True, True, 7302),
    "m2ce_minus_joint": ("gt_t2t_only", False, True, 7301),
    "m2ce_minus_gt": ("joint_fixed", True, False, 7300),
    "m2ce_minus_both": ("t2t_only", False, False, 7299),
}
EXPECTED_TRAINING_PROTOCOL = {
    "learning_rate": 6e-4,
    "warmup_ratio": 0.04,
    "num_epochs": 6,
    "expected_total_steps": 73_326,
    "batch_size": 1,
    "accumulation_steps": 1,
    "num_anchors": 256,
    "block_size": 16,
    "loss_decay_gamma": 7.0,
    "seed": 42,
    "anchor_seed": 314159,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source_manifest() -> None:
    path = HERE / "SOURCE_MANIFEST.sha256"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        source = HERE / relative
        actual = sha256_file(source)
        if actual != expected:
            raise RuntimeError(f"{source}: {actual} != {expected}")


def verify_manifest(
    path: Path, expected: dict[str, tuple[int, int]]
) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["target_revision"] != TARGET_REVISION:
        raise RuntimeError(f"{path}: target revision drift")
    if set(manifest["suites"]) != set(expected):
        raise RuntimeError(f"{path}: suite set drift")
    for suite, (prompts, responses) in expected.items():
        row = manifest["suites"][suite]
        actual_responses = sum(
            len(prompt["turns"]) for prompt in row["prompts"]
        )
        if (row["num_selected"], actual_responses) != (prompts, responses):
            raise RuntimeError(f"{path}: {suite} count drift")
        if path.name == "full.json":
            if row["prompt_set_sha256"] != FULL_PROMPT_HASHES[suite]:
                raise RuntimeError(f"{path}: {suite} prompt hash drift")


def tensor_inventory(path: Path) -> tuple[int, int]:
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        parameters = sum(
            math.prod(handle.get_slice(key).get_shape()) for key in keys
        )
    return len(keys), parameters


def verify_model(path: Path, expected_hash: str | None) -> str:
    model = path / "model.safetensors"
    config_path = path / "config.json"
    actual_hash = sha256_file(model)
    if expected_hash is not None and actual_hash != expected_hash:
        raise RuntimeError(f"{model}: checkpoint hash drift")
    if sha256_file(config_path) != CONFIG_SHA256:
        raise RuntimeError(f"{config_path}: config hash drift")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_config = {
        "architectures": ["DFlashDraftModel"],
        "block_size": 16,
        "hidden_size": 2560,
        "num_hidden_layers": EXPECTED_LAYERS,
        "vocab_size": 151936,
    }
    for key, value in expected_config.items():
        if config.get(key) != value:
            raise RuntimeError(f"{config_path}: {key} drift")
    if config["dflash_config"]["target_layer_ids"] != [1, 9, 17, 25, 33]:
        raise RuntimeError(f"{config_path}: target layer drift")
    tensors, parameters = tensor_inventory(model)
    if (tensors, parameters) != (EXPECTED_TENSORS, EXPECTED_PARAMS):
        raise RuntimeError(
            f"{model}: inventory {(tensors, parameters)} != "
            f"{(EXPECTED_TENSORS, EXPECTED_PARAMS)}"
        )
    return actual_hash


def verify_editor_state(path: Path, expected_mode: str) -> None:
    state_path = path / "training_state.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    actual_state = {
        "mode": state["mode"],
        "global_step": int(state["global_step"]),
        "completed_epoch": int(state["completed_epoch"]),
    }
    expected_state = {
        "mode": expected_mode,
        "global_step": 73_326,
        "completed_epoch": 6,
    }
    if actual_state != expected_state:
        raise RuntimeError(
            f"{state_path}: {actual_state} != {expected_state}"
        )

    train_args = state["args"]
    actual_protocol = {
        key: (
            float(getattr(train_args, key))
            if isinstance(value, float)
            else int(getattr(train_args, key))
        )
        for key, value in EXPECTED_TRAINING_PROTOCOL.items()
    }
    if actual_protocol != EXPECTED_TRAINING_PROTOCOL:
        raise RuntimeError(
            f"{state_path}: protocol drift "
            f"{actual_protocol} != {EXPECTED_TRAINING_PROTOCOL}"
        )


def verify_method_table(payload: dict) -> dict[str, dict]:
    if payload["objective"] != "weighted token CE per enabled branch":
        raise RuntimeError("objective label drifted")
    if payload["proposal_sha256"] != (
        "2c40ecbb74fee5f23614dd552a96f931"
        "3e6fddc27e8857b9868009b88ec492bb"
    ):
        raise RuntimeError("proposal identity drifted")
    if (
        int(payload["layers"]),
        int(payload["params"]),
        payload["config_sha256"],
    ) != (EXPECTED_LAYERS, EXPECTED_PARAMS, CONFIG_SHA256):
        raise RuntimeError("5L architecture identity drifted")

    methods = payload["methods"]
    if [method["id"] for method in methods] != list(EXPECTED_METHODS):
        raise RuntimeError("method order or ids drifted")
    method_by_id = {method["id"]: method for method in methods}
    for method_id, method in method_by_id.items():
        mode, joint, gt_preserve, train_job = EXPECTED_METHODS[method_id]
        actual = (
            method["training_mode"],
            bool(method["joint"]),
            bool(method["gt_preserve"]),
            int(method["training_job_id"]),
        )
        if actual != (mode, joint, gt_preserve, train_job):
            raise RuntimeError(f"{method_id}: factorial or train-job drift")
        if method["checkpoint"] != payload["proposal_checkpoint"]:
            raise RuntimeError(f"{method_id}: proposal path drift")
        if method["checkpoint_sha256"] != payload["proposal_sha256"]:
            raise RuntimeError(f"{method_id}: proposal hash drift")
        if (
            method["family"],
            int(method["layers"]),
            int(method["params"]),
        ) != ("cross_pair", EXPECTED_LAYERS, EXPECTED_PARAMS):
            raise RuntimeError(f"{method_id}: evaluator identity drift")
    return method_by_id


def freeze_or_verify_hash(
    record_path: Path,
    expected_record: dict,
    freeze: bool,
) -> None:
    if not record_path.exists():
        if not freeze:
            raise FileNotFoundError(
                f"missing smoke-frozen editor hash: {record_path}"
            )
        record_path.parent.mkdir(parents=True, exist_ok=True)
        with record_path.open("x", encoding="utf-8") as handle:
            json.dump(expected_record, handle, indent=2, sort_keys=True)
            handle.write("\n")
    actual_record = json.loads(record_path.read_text(encoding="utf-8"))
    if actual_record != expected_record:
        raise RuntimeError(
            f"{record_path}: editor identity drift "
            f"{actual_record} != {expected_record}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=list(EXPECTED_METHODS), required=True)
    parser.add_argument("--run-kind", choices=["smoke", "full"], required=True)
    parser.add_argument("--suite", choices=list(FULL_COUNTS), required=True)
    parser.add_argument("--editor-hash-record", type=Path, required=True)
    parser.add_argument("--freeze-editor-hash", action="store_true")
    args = parser.parse_args()

    if args.freeze_editor_hash != (args.run_kind == "smoke"):
        raise RuntimeError(
            "only smoke may freeze the editor hash; full must require it"
        )
    verify_source_manifest()
    if not TARGET.is_dir():
        raise FileNotFoundError(TARGET)
    verify_manifest(HERE / "manifests" / "full.json", FULL_COUNTS)
    verify_manifest(HERE / "manifests" / "smoke.json", {"gsm8k": (1, 1)})

    payload = json.loads((HERE / "methods.json").read_text(encoding="utf-8"))
    method_by_id = verify_method_table(payload)
    method = method_by_id[args.method]

    proposal_hash = verify_model(
        Path(payload["proposal_checkpoint"]), payload["proposal_sha256"]
    )
    editor_path = Path(method["editor_checkpoint"])
    verify_editor_state(editor_path, method["training_mode"])
    editor_hash = verify_model(editor_path, expected_hash=None)
    if editor_hash == proposal_hash:
        raise RuntimeError(f"{args.method}: editor unexpectedly equals proposal")

    record = {
        "method": args.method,
        "paper_row": method["paper_row"],
        "training_job_id": int(method["training_job_id"]),
        "training_mode": method["training_mode"],
        "editor_checkpoint": str(editor_path),
        "editor_sha256": editor_hash,
        "config_sha256": CONFIG_SHA256,
        "layers": EXPECTED_LAYERS,
        "params": EXPECTED_PARAMS,
        "global_step": 73_326,
        "completed_epoch": 6,
    }
    freeze_or_verify_hash(
        args.editor_hash_record, record, args.freeze_editor_hash
    )

    if args.run_kind == "full":
        baseline_path = BASELINE_ROOT / args.suite / "baseline.jsonl"
        actual_hash = sha256_file(baseline_path)
        if actual_hash != BASELINE_HASHES[args.suite]:
            raise RuntimeError(f"{baseline_path}: cached baseline drift")

    print(
        json.dumps(
            {
                "status": "validated",
                "method": args.method,
                "paper_row": method["paper_row"],
                "training_job_id": method["training_job_id"],
                "editor_checkpoint": str(editor_path),
                "editor_sha256": editor_hash,
                "suite": args.suite,
                "run_kind": args.run_kind,
                "full_prompts": sum(value[0] for value in FULL_COUNTS.values()),
                "full_responses": sum(
                    value[1] for value in FULL_COUNTS.values()
                ),
                "livecodebench_prompts": FULL_COUNTS["livecodebench"][0],
                "target_revision": TARGET_REVISION,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
