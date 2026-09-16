#!/usr/bin/env python3
"""Create or verify one method's graph/eager smoke gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


METHODS = {
    "m2ce_full",
    "m2ce_minus_joint",
    "m2ce_minus_gt",
    "m2ce_minus_both",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_gate(method: str, branch: Path, editor_record: Path) -> dict:
    graph_path = branch / f"{method}_graph.jsonl"
    eager_path = branch / f"{method}_eager.jsonl"
    comparison_path = branch / "graph_vs_eager.json"
    graph_rows = read_rows(graph_path)
    eager_rows = read_rows(eager_path)
    comparison = read_json(comparison_path)
    if len(graph_rows) != 1 or len(eager_rows) != 1:
        raise RuntimeError(f"{branch}: smoke must contain one response")
    graph = graph_rows[0]
    eager = eager_rows[0]
    for label, row, expect_graph in (
        ("graph", graph, True),
        ("eager", eager, False),
    ):
        if row["model"] != method:
            raise RuntimeError(f"{branch}: {label} model drift")
        if bool(row["cross_pair_full_graph"]) != expect_graph:
            raise RuntimeError(f"{branch}: {label} graph flag drift")
        if not row["output_matches_baseline"]:
            raise RuntimeError(f"{branch}: {label} target output mismatch")
        if int(row["target_verifications"]) != len(
            row["acceptance_lengths"]
        ):
            raise RuntimeError(f"{branch}: {label} verifier count mismatch")
    if (
        comparison["responses"],
        comparison["input_matches"],
        comparison["output_matches"],
    ) != (1, 1, 1):
        raise RuntimeError(f"{comparison_path}: graph/eager parity failed")

    identity = read_json(editor_record)
    if identity["method"] != method:
        raise RuntimeError(f"{editor_record}: method drift")
    return {
        "status": "smoke-passed",
        "method": method,
        "editor_identity": identity,
        "protocol": {
            "suite": "gsm8k",
            "prompts": 1,
            "response_turns": 1,
            "max_new_tokens": 128,
            "decode_mode": "pass2",
            "block_size": 16,
            "k_draft": 15,
            "graph_scope": (
                "frozen 5L proposal + separate 5L editor + token-canvas glue"
            ),
            "target_verifications_per_round": 1,
        },
        "graph_output_matches_target_baseline": True,
        "eager_output_matches_target_baseline": True,
        "graph_eager_output_parity": True,
        "files": {
            graph_path.name: sha256_file(graph_path),
            eager_path.name: sha256_file(eager_path),
            comparison_path.name: sha256_file(comparison_path),
        },
    }


def verify_gate(path: Path, method: str) -> dict:
    gate = read_json(path)
    expected_protocol = {
        "suite": "gsm8k",
        "prompts": 1,
        "response_turns": 1,
        "max_new_tokens": 128,
        "decode_mode": "pass2",
        "block_size": 16,
        "k_draft": 15,
        "graph_scope": (
            "frozen 5L proposal + separate 5L editor + token-canvas glue"
        ),
        "target_verifications_per_round": 1,
    }
    if gate.get("status") != "smoke-passed":
        raise RuntimeError(f"{path}: smoke did not pass")
    if gate.get("method") != method:
        raise RuntimeError(f"{path}: method drift")
    if gate.get("protocol") != expected_protocol:
        raise RuntimeError(f"{path}: protocol drift")
    if gate["editor_identity"]["method"] != method:
        raise RuntimeError(f"{path}: editor identity drift")
    for field in (
        "graph_output_matches_target_baseline",
        "eager_output_matches_target_baseline",
        "graph_eager_output_parity",
    ):
        if gate.get(field) is not True:
            raise RuntimeError(f"{path}: {field} failed")
    return gate


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--method", choices=sorted(METHODS), required=True)
    finalize.add_argument("--branch", type=Path, required=True)
    finalize.add_argument("--editor-hash-record", type=Path, required=True)
    finalize.add_argument("--out", type=Path, required=True)

    verify = subparsers.add_parser("verify")
    verify.add_argument("--method", choices=sorted(METHODS), required=True)
    verify.add_argument("--gate", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "finalize":
        gate = expected_gate(
            args.method, args.branch, args.editor_hash_record
        )
        if args.out.exists():
            if read_json(args.out) != gate:
                raise RuntimeError(f"{args.out}: existing gate drift")
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as handle:
                json.dump(gate, handle, indent=2, sort_keys=True)
                handle.write("\n")
        verify_gate(args.out, args.method)
        print(f"smoke gate passed: {args.method}")
        return

    verify_gate(args.gate, args.method)
    print(f"verified smoke gate: {args.method}")


if __name__ == "__main__":
    main()
