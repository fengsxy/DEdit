#!/usr/bin/env python3
"""Create or verify a deterministic uniform sample of a JSONL corpus."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path


ALGORITHM = "python_random_sample_line_indices_v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_indices(total_rows: int, sample_size: int, seed: int) -> list[int]:
    if not 0 < sample_size <= total_rows:
        raise ValueError("sample size must be in (0, total_rows]")
    return sorted(random.Random(seed).sample(range(total_rows), sample_size))


def index_sha256(indices: list[int]) -> str:
    digest = hashlib.sha256()
    for index in indices:
        digest.update(f"{index}\n".encode("ascii"))
    return digest.hexdigest()


def scan_input(
    input_path: Path,
    indices: list[int],
    output_handle=None,
) -> tuple[int, str, str]:
    input_digest = hashlib.sha256()
    selected_digest = hashlib.sha256()
    selected_position = 0
    row_count = 0

    with input_path.open("rb") as handle:
        for index, raw in enumerate(handle):
            input_digest.update(raw)
            row_count += 1
            if selected_position >= len(indices) or index != indices[selected_position]:
                continue
            value = json.loads(raw)
            if not isinstance(value, dict) or "conversations" not in value:
                raise ValueError(f"row {index} is not a conversations JSON object")
            selected_digest.update(raw)
            if output_handle is not None:
                output_handle.write(raw)
            selected_position += 1

    if selected_position != len(indices):
        raise ValueError(
            f"selected {selected_position} rows, expected {len(indices)}"
        )
    return row_count, input_digest.hexdigest(), selected_digest.hexdigest()


def expected_manifest(args, indices, input_sha, output_sha) -> dict:
    return {
        "algorithm": ALGORITHM,
        "input_path": str(args.input),
        "input_rows": args.expected_input_rows,
        "input_sha256": input_sha,
        "output_path": str(args.output),
        "output_rows": args.sample_size,
        "output_sha256": output_sha,
        "sample_size": args.sample_size,
        "seed": args.seed,
        "selected_index_sha256": index_sha256(indices),
        "order": "original_input_order",
    }


def create(args) -> None:
    if args.output.exists() or args.manifest.exists():
        raise FileExistsError("sample output or manifest already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    indices = selected_indices(args.expected_input_rows, args.sample_size, args.seed)
    temporary = args.output.with_name(f"{args.output.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as output_handle:
            rows, input_sha, selected_sha = scan_input(
                args.input, indices, output_handle
            )
        if rows != args.expected_input_rows:
            raise ValueError(
                f"input row count mismatch: {rows} != {args.expected_input_rows}"
            )
        if input_sha != args.expected_input_sha256:
            raise ValueError(
                f"input SHA-256 mismatch: {input_sha} != "
                f"{args.expected_input_sha256}"
            )
        if file_sha256(temporary) != selected_sha:
            raise ValueError("written sample SHA-256 mismatch")
        temporary.replace(args.output)
    finally:
        if temporary.exists():
            temporary.unlink()

    manifest = expected_manifest(args, indices, input_sha, selected_sha)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, sort_keys=True))


def verify(args) -> None:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    indices = selected_indices(args.expected_input_rows, args.sample_size, args.seed)
    rows, input_sha, selected_sha = scan_input(args.input, indices)
    if rows != args.expected_input_rows:
        raise ValueError(
            f"input row count mismatch: {rows} != {args.expected_input_rows}"
        )
    if input_sha != args.expected_input_sha256:
        raise ValueError(
            f"input SHA-256 mismatch: {input_sha} != {args.expected_input_sha256}"
        )
    if file_sha256(args.output) != selected_sha:
        raise ValueError("sample does not match the selected source rows")
    expected = expected_manifest(args, indices, input_sha, selected_sha)
    if manifest != expected:
        raise ValueError("sample manifest does not match regenerated metadata")
    print(json.dumps({"status": "ok", **expected}, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-input-rows", type=int, required=True)
    parser.add_argument("--expected-input-sha256", required=True)
    parser.add_argument("--sample-size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.verify_only:
        verify(args)
    else:
        create(args)


if __name__ == "__main__":
    main()
