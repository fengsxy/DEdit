#!/usr/bin/env python3
"""Resolve and verify one immutable Hugging Face target snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "dedit/configs/targets.json"
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--metadata-out", type=Path, required=True)
    args = parser.parse_args()

    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    try:
        target = registry["targets"][args.target]
    except KeyError as error:
        raise ValueError(f"unknown target key: {args.target}") from error
    model_id = target["model_id"]
    revision = target["revision"]
    expected_config_sha256 = target["config_sha256"]
    if not COMMIT_RE.fullmatch(revision):
        raise ValueError("target registry revision must be an exact commit SHA")
    if not SHA256_RE.fullmatch(expected_config_sha256):
        raise ValueError("target registry config digest is invalid")

    download_kwargs = {
        "repo_id": model_id,
        "revision": revision,
    }
    if args.cache_dir is not None:
        download_kwargs["cache_dir"] = str(args.cache_dir)
    snapshot = Path(snapshot_download(**download_kwargs)).resolve()
    if snapshot.name != revision:
        raise RuntimeError(
            f"resolved snapshot {snapshot} does not end in revision {revision}"
        )

    config_path = snapshot / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config_sha256 = sha256_file(config_path)
    if config_sha256 != expected_config_sha256:
        raise RuntimeError(
            "target config hash mismatch: "
            f"{config_sha256} != {expected_config_sha256}"
        )

    metadata = {
        "schema_version": 1,
        "target": args.target,
        "model_id": model_id,
        "revision": revision,
        "snapshot_path": str(snapshot),
        "config_sha256": config_sha256,
    }
    if args.metadata_out.is_file():
        previous = json.loads(args.metadata_out.read_text(encoding="utf-8"))
        identity_fields = ("model_id", "revision", "config_sha256")
        if any(previous.get(field) != metadata[field] for field in identity_fields):
            raise RuntimeError(
                f"{args.metadata_out} belongs to a different target snapshot"
            )
    atomic_write_json(args.metadata_out, metadata)
    print(snapshot)


if __name__ == "__main__":
    main()
