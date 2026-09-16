#!/usr/bin/env python3
"""Fail closed on one distributed cross-pair result cell."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--methods", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--graph", choices=["true", "false"], required=True)
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    method_payload = load_json(args.methods)
    method_by_id = {
        method["id"]: method for method in method_payload["methods"]
    }
    method = method_by_id[args.model]
    suite = manifest["suites"][args.suite]
    expected_responses = sum(
        len(prompt["turns"]) for prompt in suite["prompts"]
    )
    expect_graph = args.graph == "true"

    rows = load_rows(args.output)
    summary = load_json(args.output.with_suffix(".summary.json"))
    if len(rows) != expected_responses:
        raise RuntimeError(
            f"{args.output}: {len(rows)} responses != {expected_responses}"
        )

    expected_summary = {
        "model": args.model,
        "display": method["display"],
        "suite": args.suite,
        "decode_mode": "pass2",
        "params": int(method["params"]),
        "editor_params": int(method["params"]),
        "num_draft_passes": 2,
        "cross_pair_full_graph": expect_graph,
        "block_size": 16,
        "k_draft": 15,
        "num_responses": expected_responses,
        "prompt_set_sha256": suite["prompt_set_sha256"],
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            raise RuntimeError(
                f"{args.output}: {key}={summary.get(key)!r} != {expected!r}"
            )

    expected_keys = collections.Counter(
        (
            int(prompt["original_index"]),
            turn_index,
            prompt["turns_sha256"],
        )
        for prompt in suite["prompts"]
        for turn_index, _ in enumerate(prompt["turns"])
    )
    actual_keys = collections.Counter()
    for index, row in enumerate(rows):
        key = (
            int(row["original_index"]),
            int(row["turn_index"]),
            row["turns_sha256"],
        )
        actual_keys[key] += 1
        expected_row = {
            "model": args.model,
            "family": "cross_pair",
            "suite": args.suite,
            "decode_mode": "pass2",
            "num_draft_passes": 2,
            "cross_pair_full_graph": expect_graph,
            "k_draft": 15,
            "block_size": 16,
        }
        for field, expected in expected_row.items():
            if row.get(field) != expected:
                raise RuntimeError(
                    f"{args.output} row {index}: "
                    f"{field}={row.get(field)!r} != {expected!r}"
                )
        acceptance = row["acceptance_lengths"]
        pass1 = row["pass1_acceptance_lengths"]
        if not acceptance or len(pass1) != len(acceptance):
            raise RuntimeError(f"{args.output} row {index}: bad pass lengths")
        if any(not 1 <= int(value) <= 16 for value in acceptance + pass1):
            raise RuntimeError(
                f"{args.output} row {index}: acceptance outside [1, 16]"
            )
        if int(row["target_verifications"]) != len(acceptance):
            raise RuntimeError(
                f"{args.output} row {index}: verifier count mismatch"
            )
    if actual_keys != expected_keys:
        raise RuntimeError(f"{args.output}: response-key multiset mismatch")

    print(
        f"validated {args.model}/{args.suite}: "
        f"{expected_responses} responses, graph={expect_graph}"
    )


if __name__ == "__main__":
    main()
