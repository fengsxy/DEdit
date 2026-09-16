#!/usr/bin/env python3
"""Verify a fresh same-allocation baseline against the frozen 8B baseline."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def load_rows(path: Path) -> dict[tuple[int, int, str, int], dict]:
    rows = {}
    occurrences: collections.Counter[tuple[int, int, str]] = (
        collections.Counter()
    )
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            base_key = (
                int(row["original_index"]),
                int(row["turn_index"]),
                row["turns_sha256"],
            )
            occurrence = occurrences[base_key]
            occurrences[base_key] += 1
            rows[(*base_key, occurrence)] = row
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--suite", required=True)
    args = parser.parse_args()

    candidate = load_rows(args.candidate)
    reference = load_rows(args.reference)
    if candidate.keys() != reference.keys():
        raise RuntimeError(f"{args.suite}: baseline response identities differ")

    for key in candidate:
        fresh = candidate[key]
        frozen = reference[key]
        if fresh["input_token_sha256"] != frozen["input_token_sha256"]:
            raise RuntimeError(f"{args.suite}:{key}: baseline input differs")
        if (
            fresh["baseline_output_sha256"]
            != frozen["baseline_output_sha256"]
        ):
            raise RuntimeError(f"{args.suite}:{key}: baseline output differs")

    print(
        f"{args.suite}: fresh same-allocation baseline matches frozen "
        f"Qwen3-8B baseline on {len(candidate)} responses"
    )


if __name__ == "__main__":
    main()
