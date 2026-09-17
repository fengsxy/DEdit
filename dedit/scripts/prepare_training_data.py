#!/usr/bin/env python3
"""Materialize the pinned DEdit training JSONL and paper sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator

try:
    from .sample_jsonl import ALGORITHM
    from .sample_jsonl import create as create_sample
    from .sample_jsonl import file_sha256
    from .sample_jsonl import verify as verify_sample
except ImportError:
    from sample_jsonl import ALGORITHM
    from sample_jsonl import create as create_sample
    from sample_jsonl import file_sha256
    from sample_jsonl import verify as verify_sample

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "dedit/data/datasets.json"


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported dataset registry schema")
    datasets = payload.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("dataset registry has no datasets")
    return payload


def normalize_record(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    if row.get("generator") != config["expected_generator"]:
        raise ValueError(f"unexpected generator: {row.get('generator')!r}")
    if row.get("thinking") not in (0, False):
        raise ValueError(f"thinking must be disabled, got {row.get('thinking')!r}")

    conversations = row.get("conversations")
    if not isinstance(conversations, list):
        raise ValueError("conversations must be a list")
    roles = []
    normalized = []
    for message in conversations:
        if not isinstance(message, dict):
            raise ValueError("each conversation message must be an object")
        if "role" not in message or "content" not in message:
            raise ValueError("message role or content is missing")
        role = str(message["role"])
        content = str(message["content"])
        roles.append(role)
        normalized.append({"role": role, "content": content})
    if roles != config["expected_role_pattern"]:
        raise ValueError(f"unexpected role pattern: {roles!r}")
    return {"conversations": normalized}


def serialize_record(record: dict[str, Any], separator_style: str) -> bytes:
    kwargs: dict[str, Any] = {"ensure_ascii": False}
    if separator_style == "compact":
        kwargs["separators"] = (",", ":")
    elif separator_style != "default":
        raise ValueError(f"unsupported JSON separator style: {separator_style}")
    return (json.dumps(record, **kwargs) + "\n").encode("utf-8")


def scan_canonical_jsonl(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    rows = 0
    with path.open("rb") as handle:
        for index, raw in enumerate(handle):
            digest.update(raw)
            rows += 1
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at canonical row {index}") from error
            if list(record) != ["conversations"]:
                raise ValueError(f"unexpected canonical fields at row {index}")
            conversations = record["conversations"]
            if not isinstance(conversations, list):
                raise ValueError(f"invalid conversations at row {index}")
            for message in conversations:
                if not isinstance(message, dict) or list(message) != [
                    "role",
                    "content",
                ]:
                    raise ValueError(f"invalid message schema at row {index}")
                if not all(isinstance(message[key], str) for key in message):
                    raise ValueError(f"invalid message values at row {index}")
    return rows, digest.hexdigest()


def validate_full_file(path: Path, config: dict[str, Any]) -> tuple[int, str]:
    rows, digest = scan_canonical_jsonl(path)
    expected_rows = config["expected_rows"]
    expected_digest = config["canonical_jsonl"]["sha256"]
    if rows != expected_rows:
        raise ValueError(f"canonical row count mismatch: {rows} != {expected_rows}")
    if digest != expected_digest:
        raise ValueError(f"canonical SHA-256 mismatch: {digest} != {expected_digest}")
    return rows, digest


def load_source_rows(
    config: dict[str, Any], cache_dir: Path | None
) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "huggingface_hub and pyarrow are required; install this repository first"
        ) from error

    kwargs: dict[str, Any] = {
        "repo_id": config["hf_repo_id"],
        "repo_type": "dataset",
        "revision": config["hf_revision"],
        "allow_patterns": [config["parquet_glob"]],
    }
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    snapshot = Path(snapshot_download(**kwargs))
    parquet_files = sorted(snapshot.glob(config["parquet_glob"]))
    if not parquet_files:
        raise FileNotFoundError(
            f"no Parquet files matched {config['parquet_glob']!r} in {snapshot}"
        )

    parquet_readers = [pq.ParquetFile(path) for path in parquet_files]
    source_rows = sum(reader.metadata.num_rows for reader in parquet_readers)
    if source_rows != config["expected_rows"]:
        raise ValueError(
            f"Hugging Face row count mismatch: {source_rows} != "
            f"{config['expected_rows']}"
        )
    expected_columns = set(config["source_columns"])
    for path, reader in zip(parquet_files, parquet_readers):
        observed_columns = set(reader.schema_arrow.names)
        if observed_columns != expected_columns:
            raise ValueError(
                f"Hugging Face columns drifted in {path.name}: "
                f"{sorted(observed_columns)!r} != {sorted(expected_columns)!r}"
            )

    for reader in parquet_readers:
        for batch in reader.iter_batches(
            batch_size=1024,
            columns=config["source_columns"],
            use_threads=True,
        ):
            yield from batch.to_pylist()


def materialize_full_file(
    output_path: Path, config: dict[str, Any], cache_dir: Path | None
) -> tuple[int, str]:
    if output_path.exists():
        print(f"verifying existing canonical JSONL: {output_path}")
        return validate_full_file(output_path, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f"{output_path.name}.tmp.{os.getpid()}")
    digest = hashlib.sha256()
    rows = 0
    separator_style = config["canonical_jsonl"]["json_separators"]
    try:
        source_rows = load_source_rows(config, cache_dir)
        with temporary.open("wb") as handle:
            for index, source_row in enumerate(source_rows):
                try:
                    record = normalize_record(source_row, config)
                except ValueError as error:
                    raise ValueError(f"source row {index}: {error}") from error
                raw = serialize_record(record, separator_style)
                handle.write(raw)
                digest.update(raw)
                rows += 1
                if rows % 50000 == 0:
                    print(f"converted {rows:,} rows", file=sys.stderr)

        expected_rows = config["expected_rows"]
        expected_digest = config["canonical_jsonl"]["sha256"]
        if rows != expected_rows:
            raise ValueError(f"converted row count mismatch: {rows} != {expected_rows}")
        actual_digest = digest.hexdigest()
        if actual_digest != expected_digest:
            raise ValueError(
                f"converted SHA-256 mismatch: {actual_digest} != {expected_digest}"
            )
        temporary.replace(output_path)
        return rows, actual_digest
    finally:
        if temporary.exists():
            temporary.unlink()


def sample_args(
    full_path: Path,
    sample_path: Path,
    manifest_path: Path,
    config: dict[str, Any],
) -> argparse.Namespace:
    paper_sample = config["paper_sample"]
    return argparse.Namespace(
        input=full_path,
        output=sample_path,
        manifest=manifest_path,
        expected_input_rows=config["expected_rows"],
        expected_input_sha256=config["canonical_jsonl"]["sha256"],
        sample_size=paper_sample["rows"],
        seed=paper_sample["seed"],
    )


def ensure_smoke_sample(
    full_path: Path,
    output_dir: Path,
    config: dict[str, Any],
    verify_only: bool,
) -> Path:
    smoke = config["smoke_sample"]
    smoke_path = output_dir / smoke["filename"]
    prefix = bytearray()
    with full_path.open("rb") as handle:
        for _ in range(smoke["rows"]):
            raw = handle.readline()
            if not raw:
                raise ValueError("canonical JSONL is shorter than the smoke sample")
            prefix.extend(raw)
    expected = bytes(prefix)
    digest = hashlib.sha256(expected).hexdigest()
    if digest != smoke["sha256"]:
        raise ValueError("source-ordered smoke sample SHA-256 drifted")

    if smoke_path.exists():
        if smoke_path.read_bytes() != expected:
            raise ValueError("existing smoke sample does not match canonical JSONL")
    elif verify_only:
        raise FileNotFoundError(smoke_path)
    else:
        temporary = smoke_path.with_name(f"{smoke_path.name}.tmp.{os.getpid()}")
        try:
            temporary.write_bytes(expected)
            temporary.replace(smoke_path)
        finally:
            if temporary.exists():
                temporary.unlink()
    return smoke_path


def ensure_paper_sample(
    full_path: Path,
    output_dir: Path,
    config: dict[str, Any],
    verify_only: bool,
) -> tuple[Path, Path]:
    paper_sample = config["paper_sample"]
    sample_path = output_dir / paper_sample["filename"]
    manifest_path = output_dir / paper_sample["manifest_filename"]
    args = sample_args(full_path, sample_path, manifest_path, config)

    if verify_only or (sample_path.exists() and manifest_path.exists()):
        if not sample_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError("paper sample or its manifest is missing")
        verify_sample(args)
    elif sample_path.exists() or manifest_path.exists():
        raise FileExistsError(
            "paper sample and manifest must both exist or both be absent"
        )
    else:
        create_sample(args)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("algorithm") != ALGORITHM:
        raise ValueError("paper sample algorithm drifted")
    if manifest.get("output_sha256") != paper_sample["sha256"]:
        raise ValueError("paper sample SHA-256 does not match the registry")
    if manifest.get("selected_index_sha256") != paper_sample["selected_index_sha256"]:
        raise ValueError("paper sample selected-index SHA-256 drifted")
    if file_sha256(sample_path) != paper_sample["sha256"]:
        raise ValueError("paper sample file SHA-256 does not match the registry")
    return sample_path, manifest_path


def write_data_manifest(
    output_dir: Path,
    dataset_key: str,
    config: dict[str, Any],
    rows: int,
    digest: str,
    smoke_path: Path,
) -> Path:
    path = output_dir / config["canonical_jsonl"]["manifest_filename"]
    payload = {
        "schema_version": 1,
        "dataset_key": dataset_key,
        "source": {
            "hf_repo_id": config["hf_repo_id"],
            "hf_revision": config["hf_revision"],
            "split": config["split"],
        },
        "target": {
            "model_id": config["target_model_id"],
            "revision": config["target_revision"],
            "chat_template": config["chat_template"],
            "enable_thinking": config["enable_thinking"],
        },
        "canonical_jsonl": {
            "filename": config["canonical_jsonl"]["filename"],
            "rows": rows,
            "sha256": digest,
        },
        "smoke_sample": {
            "filename": smoke_path.name,
            "rows": config["smoke_sample"]["rows"],
            "sha256": config["smoke_sample"]["sha256"],
        },
        "registry": str(REGISTRY_PATH.relative_to(ROOT)),
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def parse_args() -> argparse.Namespace:
    registry = load_registry()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=sorted(registry["datasets"]), required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-paper-sample", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry = load_registry()
    config = registry["datasets"][args.dataset]
    output_dir = args.output_dir.resolve()
    full_path = output_dir / config["canonical_jsonl"]["filename"]

    if args.verify_only:
        if not full_path.is_file():
            raise FileNotFoundError(full_path)
        rows, digest = validate_full_file(full_path, config)
    else:
        rows, digest = materialize_full_file(full_path, config, args.cache_dir)

    smoke_path = ensure_smoke_sample(full_path, output_dir, config, args.verify_only)
    outputs = {
        "canonical_jsonl": str(full_path),
        "smoke_sample": str(smoke_path),
        "rows": rows,
        "sha256": digest,
    }
    if not args.skip_paper_sample:
        sample_path, sample_manifest = ensure_paper_sample(
            full_path, output_dir, config, args.verify_only
        )
        outputs["paper_sample"] = str(sample_path)
        outputs["paper_sample_manifest"] = str(sample_manifest)
    data_manifest = write_data_manifest(
        output_dir,
        args.dataset,
        config,
        rows,
        digest,
        smoke_path,
    )
    outputs["data_manifest"] = str(data_manifest)
    print(json.dumps({"status": "ok", **outputs}, sort_keys=True))


if __name__ == "__main__":
    main()
