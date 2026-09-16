#!/usr/bin/env python3
"""Materialize one deterministic untrained 5L B16 editor state."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig

from checkpoint_dflash import DFlashDraftModel


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"fresh-init output already exists: {output_root}")

    config_path = Path(args.config).resolve()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        payload["num_hidden_layers"] != 5
        or payload["block_size"] != 16
        or payload["dflash_config"]["target_layer_ids"]
        != [1, 9, 17, 25, 33]
    ):
        raise RuntimeError("unexpected 5L B16 editor config")

    torch.manual_seed(args.seed)
    config = AutoConfig.from_pretrained(
        config_path, trust_remote_code=True
    )
    model = DFlashDraftModel(config).to(dtype=torch.bfloat16)
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in sorted(model.state_dict().items())
    }
    parameter_count = sum(tensor.numel() for tensor in state.values())
    if len(state) != 58:
        raise RuntimeError(f"expected 58 editor tensors, got {len(state)}")
    if parameter_count != 537_427_200:
        raise RuntimeError(
            f"expected 537427200 parameters, got {parameter_count}"
        )

    dflash_dir = output_root / "dflash_b16"
    dflash_dir.mkdir(parents=True)

    model_path = dflash_dir / "model.safetensors"
    save_file(state, model_path, metadata={"format": "pt"})

    source = Path(__file__).with_name("checkpoint_dflash.py")
    shutil.copy2(config_path, dflash_dir / "config.json")
    shutil.copy2(source, dflash_dir / "dflash.py")

    model_hash = sha256_file(model_path)
    metadata = {
        "initialization": "standard_untrained_dflash_5l",
        "trained_steps": 0,
        "seed": args.seed,
        "dtype": "bfloat16",
        "initializer_range": float(config.initializer_range),
        "model_sha256": model_hash,
        "model_tensor_count": len(state),
        "model_parameter_count": parameter_count,
        "modeling_source_sha256": sha256_file(source),
        "torch_version": torch.__version__,
        "config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
            "block_size": payload["block_size"],
            "num_hidden_layers": payload["num_hidden_layers"],
            "target_layer_ids": payload["dflash_config"][
                "target_layer_ids"
            ],
        },
    }
    text = json.dumps(metadata, indent=2) + "\n"
    (output_root / "FRESH_INIT.json").write_text(text, encoding="utf-8")
    (dflash_dir / "FRESH_INIT.json").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
