#!/usr/bin/env python3
"""Dependency-free helpers for restartable full-trace evaluation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_sha256(token_ids: list[int]) -> str:
    payload = ",".join(str(int(token_id)) for token_id in token_ids)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def load_baseline_rows(
    path: str | Path | None,
) -> tuple[dict[tuple[int, int], dict[str, Any]], str | None]:
    if path is None:
        return {}, None
    path = Path(path)
    rows: dict[tuple[int, int], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (int(row["original_index"]), int(row["turn_index"]))
            if key in rows:
                identity_fields = (
                    "turns_sha256",
                    "input_token_sha256",
                    "input_tokens",
                    "baseline_output_sha256",
                    "baseline_output_tokens",
                    "baseline_output_text",
                )
                if all(
                    rows[key].get(field) == row.get(field)
                    for field in identity_fields
                ):
                    continue
                raise RuntimeError(
                    f"{path}: conflicting duplicate baseline key {key}"
                )
            rows[key] = row
    if not rows:
        raise RuntimeError(f"{path}: baseline is empty")
    return rows, sha256_file(path)


def select_aligned_baseline(
    baseline_rows: dict[tuple[int, int], dict[str, Any]],
    key: tuple[int, int],
    input_hash: str,
    *,
    required: bool,
) -> tuple[dict[str, Any] | None, bool | None]:
    candidate = baseline_rows.get(key)
    baseline = candidate
    input_match = None
    if candidate is not None:
        expected_hash = candidate.get("input_token_sha256")
        if expected_hash is not None:
            input_match = input_hash == expected_hash
            if not input_match:
                baseline = None
    if required and baseline is None:
        raise RuntimeError(
            f"multi-turn prompt {key} requires an input-matched "
            "frozen baseline"
        )
    return baseline, input_match


def atomic_write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def compare_token_sequences(
    source_ids: list[int],
    output_ids: list[int],
    target_ids: list[int],
    source_accepted: int,
    output_accepted: int,
) -> dict[str, Any]:
    """Describe every token edit and whether it repairs or corrupts the prefix."""
    if not (len(source_ids) == len(output_ids) == len(target_ids)):
        raise ValueError("source, output, and target sequences must align")
    if not 0 <= source_accepted <= len(source_ids):
        raise ValueError("source_accepted is outside the proposal")

    changed_positions = [
        index
        for index, (before, after) in enumerate(zip(source_ids, output_ids))
        if int(before) != int(after)
    ]
    changes = [
        {
            "position": index,
            "before_id": int(source_ids[index]),
            "after_id": int(output_ids[index]),
            "target_id": int(target_ids[index]),
            "before_was_target": int(source_ids[index]) == int(target_ids[index]),
            "after_is_target": int(output_ids[index]) == int(target_ids[index]),
        }
        for index in changed_positions
    ]
    corrupted_positions = [
        index for index in changed_positions if index < source_accepted
    ]
    first_rejection = (
        source_accepted if source_accepted < len(source_ids) else None
    )
    first_rejection_repaired = (
        first_rejection is not None
        and int(output_ids[first_rejection]) == int(target_ids[first_rejection])
    )

    return {
        "source_accepted_proposals": int(source_accepted),
        "output_accepted_proposals": int(output_accepted),
        "accepted_delta": int(output_accepted) - int(source_accepted),
        "changed_positions": changed_positions,
        "changes": changes,
        "num_changes": len(changed_positions),
        "accepted_prefix_corrupted": bool(corrupted_positions),
        "accepted_prefix_corrupted_positions": corrupted_positions,
        "first_rejection_position": first_rejection,
        "first_rejection_changed": (
            first_rejection in changed_positions
            if first_rejection is not None
            else False
        ),
        "first_rejection_repaired": bool(first_rejection_repaired),
    }


def classify_native_acceptance_alignment(
    trace_lengths: list[int],
    native_lengths: list[int],
    events: list[dict[str, Any]],
) -> str:
    """Classify exact alignment and the one legacy terminal-EOS artifact."""
    trace = [int(value) for value in trace_lengths]
    native = [int(value) for value in native_lengths]
    if trace == native:
        return "exact"

    if (
        len(trace) == len(native) + 1
        and trace[:-1] == native
        and len(events) == len(trace)
    ):
        emission = events[-1].get("trajectory_emission", {})
        emitted_ids = emission.get("emitted_ids", [])
        if (
            emission.get("stop_hit") is True
            and len(emitted_ids) == 1
            and not emission.get("terminal_bonus_emitted", False)
        ):
            return "legacy_extra_terminal_stop_round"

    return "mismatch"


def load_jsonl_and_repair_tail(
    path: str | Path,
) -> tuple[list[dict[str, Any]], bool]:
    """Read a shard and truncate only an incomplete final JSONL record."""
    path = Path(path)
    if not path.exists():
        return [], False

    rows: list[dict[str, Any]] = []
    valid_end = 0
    repaired = False
    with path.open("rb") as handle:
        while True:
            line_start = handle.tell()
            line = handle.readline()
            if not line:
                valid_end = handle.tell()
                break
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if handle.readline():
                    raise RuntimeError(
                        f"{path}: malformed JSONL record before the file tail "
                        f"at byte {line_start}"
                    )
                valid_end = line_start
                repaired = True
                break
            if not isinstance(row, dict):
                raise RuntimeError(f"{path}: JSONL records must be objects")
            rows.append(row)
            valid_end = handle.tell()

    if repaired:
        with path.open("r+b") as handle:
            handle.truncate(valid_end)
    return rows, repaired


def append_jsonl_durable(path: str | Path, payload: dict[str, Any]) -> None:
    """Append one complete response record and fsync it before returning."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    with path.open("ab", buffering=0) as handle:
        handle.write(encoded)
        os.fsync(handle.fileno())
