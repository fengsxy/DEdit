#!/usr/bin/env python3
"""Create a lean, hash-sealed inference checkpoint directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


REQUIRED = ("config.json", "dflash.py")
OPTIONAL = ("model.safetensors.index.json",)
WEIGHT_PATTERNS = ("model.safetensors", "model-*.safetensors")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--lineage", required=True)
    parser.add_argument(
        "--source-label",
        help="Public, non-path identifier for the source checkpoint.",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")

    files: list[Path] = []
    for name in REQUIRED:
        path = source / name
        if not path.is_file():
            raise FileNotFoundError(path)
        files.append(path)
    for name in OPTIONAL:
        path = source / name
        if path.is_file():
            files.append(path)

    for pattern in WEIGHT_PATTERNS:
        files.extend(sorted(source.glob(pattern)))
    files = list(dict.fromkeys(files))
    if not any(path.suffix == ".safetensors" for path in files):
        raise RuntimeError("no safetensors model weights found")

    output.mkdir(parents=True)
    manifest = {
        "model_id": args.model_id,
        "target_model": args.target_model,
        "source_checkpoint": args.source_label or source.name,
        "lineage": args.lineage,
        "files": {},
    }
    for path in files:
        destination = output / path.name
        shutil.copy2(path, destination)
        manifest["files"][path.name] = {
            "bytes": destination.stat().st_size,
            "sha256": sha256(destination),
        }

    (output / "checkpoint_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
