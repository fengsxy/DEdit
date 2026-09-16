#!/usr/bin/env python3
"""Register the pinned Qwen3-8B W32 checkpoint in the frozen evaluator."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import unified_eval

HERE = Path(__file__).resolve().parent
EXPECTED_TARGET_LAYERS = [1, 9, 17, 25, 33]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    model_key = os.environ.get("EVAL_MODEL_KEY", "").strip()
    models = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    if model_key not in models:
        raise RuntimeError(f"unknown EVAL_MODEL_KEY: {model_key!r}")

    item = models[model_key]
    checkpoint_env = item["checkpoint_env"]
    checkpoint_value = os.environ.get(checkpoint_env, "").strip()
    if not checkpoint_value:
        raise RuntimeError(
            f"set {checkpoint_env} to the downloaded {item['hf_repo']} directory"
        )
    checkpoint = Path(checkpoint_value).expanduser().resolve()
    config_path = checkpoint / "config.json"
    implementation_path = checkpoint / "dflash.py"
    if sha256_file(config_path) != item["config_sha256"]:
        raise RuntimeError(f"{model_key}: checkpoint config hash drifted")
    if sha256_file(implementation_path) != item["dflash_sha256"]:
        raise RuntimeError(f"{model_key}: checkpoint implementation hash drifted")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if int(config["block_size"]) != int(item["window"]):
        raise RuntimeError(f"{model_key}: block size drifted")
    if config["dflash_config"]["target_layer_ids"] != EXPECTED_TARGET_LAYERS:
        raise RuntimeError(f"{model_key}: target layers drifted")

    if model_key in unified_eval.MODELS:
        raise RuntimeError(f"model key already exists: {model_key}")
    unified_eval.MODELS[model_key] = {
        "checkpoint": checkpoint,
        "family": "gt_preserve",
        "layers": 5,
        "params": 1_048_626_432,
        "display": item["display"],
    }

    original_load_draft = unified_eval.load_draft

    def checked_load_draft(public_model, spec, device, attn_impl):
        draft, n_params = original_load_draft(public_model, spec, device, attn_impl)
        if int(draft.block_size) != int(item["window"]):
            raise RuntimeError(f"{model_key}: loaded block size drifted")
        if [int(value) for value in draft.target_layer_ids] != (EXPECTED_TARGET_LAYERS):
            raise RuntimeError(f"{model_key}: loaded target layers drifted")
        return draft, n_params

    unified_eval.load_draft = checked_load_draft
    return unified_eval.main()


if __name__ == "__main__":
    raise SystemExit(main())
