#!/usr/bin/env python3
"""Validate the public Qwen3-8B DEdit evaluator and checkpoint."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
TARGET_MODEL = "Qwen/Qwen3-8B"
TARGET_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_LAYERS = [1, 9, 17, 25, 33]
SUITES = {
    "gsm8k": (1319, 1319),
    "math500": (500, 500),
    "aime25": (30, 30),
    "humaneval": (164, 164),
    "mbpp": (257, 257),
    "livecodebench": (1055, 1055),
    "mt-bench": (80, 160),
}
PIN = {
    "commit": "94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756",
    "benchmark_sha256": "12100b7084d2e0b50be3d9c36092361310445fb8daed951e494863489fbd6bdf",
    "model_sha256": "6dfb12d0eeebe085d78d23fc816a481a8b25257fd76891e939a41423c29c697b",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def saved_arg(saved_args, name: str):
    if isinstance(saved_args, dict):
        return saved_args.get(name)
    return getattr(saved_args, name, None)


def registry_item() -> dict:
    models = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    if list(models) != ["ce_w32"]:
        raise RuntimeError("model registry keys drifted")
    return models["ce_w32"]


def verify_manifest(path: Path, full: bool) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("target_model") != TARGET_MODEL:
        raise RuntimeError(f"{path}: target model drifted")
    if data.get("target_revision") != TARGET_REVISION:
        raise RuntimeError(f"{path}: target revision drifted")
    if data.get("pin") != PIN:
        raise RuntimeError(f"{path}: public DFlash source pin drifted")
    if set(data.get("suites", {})) != set(SUITES):
        raise RuntimeError(f"{path}: suite set drifted")
    for suite_name, (full_prompts, full_responses) in SUITES.items():
        suite = data["suites"][suite_name]
        responses = sum(len(item["turns"]) for item in suite["prompts"])
        expected_prompts = full_prompts if full else 20
        expected_responses = (
            full_responses if full else (40 if suite_name == "mt-bench" else 20)
        )
        if int(suite["num_selected"]) != expected_prompts:
            raise RuntimeError(f"{path}: {suite_name} prompt count drifted")
        if responses != expected_responses:
            raise RuntimeError(f"{path}: {suite_name} response count drifted")
    return {
        "path": str(path.relative_to(REPO_ROOT)),
        "sha256": sha256_file(path),
    }


def verify_checkpoint(checkpoint: Path, item: dict) -> dict:
    paths = {
        "model": checkpoint / "model.safetensors",
        "config": checkpoint / "config.json",
        "implementation": checkpoint / "dflash.py",
        "state": checkpoint / "training_state.pt",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if paths["model"].stat().st_size != int(item["model_bytes"]):
        raise RuntimeError("checkpoint model size drifted")
    if paths["state"].stat().st_size < int(item["training_state_min_bytes"]):
        raise RuntimeError("training state is unexpectedly small")

    hashes = {name: sha256_file(path) for name, path in paths.items()}
    expected_hashes = {
        "model": item["model_sha256"],
        "config": item["config_sha256"],
        "implementation": item["dflash_sha256"],
    }
    for name, expected in expected_hashes.items():
        if hashes[name] != expected:
            raise RuntimeError(f"checkpoint {name} hash drifted")

    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    expected_config = {
        "architectures": ["DFlashDraftModel"],
        "block_size": 32,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 5,
        "num_target_layers": 36,
        "vocab_size": 151936,
    }
    for name, expected in expected_config.items():
        if config.get(name) != expected:
            raise RuntimeError(f"checkpoint config {name} drifted")
    if config["dflash_config"]["target_layer_ids"] != TARGET_LAYERS:
        raise RuntimeError("checkpoint target layers drifted")

    import torch

    state = torch.load(paths["state"], map_location="cpu", weights_only=False)
    if int(state["global_step"]) != 3000 or int(state["epoch"]) != 0:
        raise RuntimeError("checkpoint training boundary drifted")
    expected_args = {
        "block_size": 32,
        "num_anchors": 192,
        "loss_decay_gamma": 15.0,
        "seed": 42,
        "ce_alpha": 1.0,
        "l1_alpha": 0.0,
        "oput_mode": "gt_guided",
        "oput_pass1_loss": "all",
        "oput_pass2_fill": "token",
        "oput_pass2_loss": "all",
        "stop_after_step": 3000,
    }
    for name, expected in expected_args.items():
        if saved_arg(state["args"], name) != expected:
            raise RuntimeError(f"checkpoint argument {name} drifted")
    del state
    gc.collect()

    return {
        "path": str(checkpoint),
        "model_bytes": paths["model"].stat().st_size,
        "hashes": hashes,
    }


def verify_public_dflash() -> dict:
    sys.path.insert(0, str(REPO_ROOT / "dedit" / "scripts"))
    import official_aligned_eval

    _benchmark, _model, observed = official_aligned_eval.import_pinned_dflash(
        Path(os.environ.get("UE_PINNED_REPO", REPO_ROOT / "vendor" / "dflash"))
    )
    return observed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--static-only", action="store_true")
    args = parser.parse_args()

    item = registry_item()
    result = {
        "target_model": TARGET_MODEL,
        "target_revision": TARGET_REVISION,
        "manifests": {
            "screen": verify_manifest(HERE / "manifests" / "screen.json", False),
            "full": verify_manifest(HERE / "manifests" / "full.json", True),
        },
    }
    if not args.static_only:
        checkpoint = args.checkpoint
        if checkpoint is None:
            value = os.environ.get(item["checkpoint_env"], "").strip()
            if not value:
                parser.error(f"--checkpoint or {item['checkpoint_env']} is required")
            checkpoint = Path(value)
        result["checkpoint"] = verify_checkpoint(
            checkpoint.expanduser().resolve(), item
        )
        result["public_dflash"] = verify_public_dflash()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
