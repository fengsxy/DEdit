#!/usr/bin/env python3
"""Extract readable paired repairs from the fixed-P1 counterfactual."""

from __future__ import annotations

import argparse
import heapq
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from summarize_counterfactual import (
    CAMPAIGNS,
    COMMON_PROPOSALS,
    accepted_prefix,
    load_shard_rows,
)
from trace_utils import atomic_write_json


def decode(tokenizer, token_ids: list[int]) -> str:
    return tokenizer.decode(
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def classify(bidir_repair: bool, causal_repair: bool) -> str:
    if bidir_repair and not causal_repair:
        return "bidir_only_first_error_repair"
    if causal_repair and not bidir_repair:
        return "causal_only_first_error_repair"
    if bidir_repair:
        return "both_repair"
    return "neither_repairs"


def build_example(
    tokenizer,
    row: dict[str, Any],
    event: dict[str, Any],
) -> tuple[str, float, dict[str, Any]] | None:
    offset = int(event["generated_offset"])
    canonical = [
        int(value)
        for value in row["output_token_ids"][
            offset + 1 : offset + 1 + COMMON_PROPOSALS
        ]
    ]
    if len(canonical) != COMMON_PROPOSALS:
        return None
    arms = event["arms"]
    proposal_ids = {
        name: [int(value) for value in arms[name]["proposal_ids"]]
        for name in (
            "dedit_p1_common16",
            "domino_causal_common16",
            "dedit_p2_common16",
            "dedit_p2_explicit_bidir_common16",
            "dedit_p2_causal_common16",
            "dedit_p3_common16",
            "dedit_p3_explicit_bidir_recursive_common16",
            "dedit_p3_causal_recursive_common16",
        )
    }
    accepted = {
        name: accepted_prefix(values, canonical)
        for name, values in proposal_ids.items()
    }
    first_rejection = accepted["dedit_p1_common16"]
    if first_rejection >= COMMON_PROPOSALS:
        return None
    bidir_repair = (
        accepted["dedit_p2_explicit_bidir_common16"] > first_rejection
    )
    causal_repair = (
        accepted["dedit_p2_causal_common16"] > first_rejection
    )
    category = classify(bidir_repair, causal_repair)
    score = float(
        abs(
            accepted["dedit_p2_explicit_bidir_common16"]
            - accepted["dedit_p2_causal_common16"]
        )
        + abs(
            accepted["dedit_p3_explicit_bidir_recursive_common16"]
            - accepted["dedit_p3_causal_recursive_common16"]
        )
    )
    payload = {
        "category": category,
        "score": score,
        "record_key": row["record_key"],
        "suite": row["suite"],
        "manifest_key": row["manifest_key"],
        "round_index": int(event["round_index"]),
        "generated_offset": offset,
        "first_rejection": first_rejection,
        "context_tail": event["context_tail_text"],
        "accepted_proposals": accepted,
        "canonical": {
            "ids": canonical,
            "text": decode(tokenizer, canonical),
        },
        "proposals": {
            name: {
                "ids": values,
                "text": decode(tokenizer, values),
            }
            for name, values in proposal_ids.items()
        },
    }
    return category, score, payload


def collect_examples(
    output_root: Path,
    tokenizer,
    limit_per_category: int,
) -> dict[str, list[dict[str, Any]]]:
    heaps: dict[str, list[tuple[float, int, dict[str, Any]]]] = defaultdict(
        list
    )
    serial = 0
    for _, (campaign, suites) in CAMPAIGNS.items():
        for suite in suites:
            for row in load_shard_rows(output_root / campaign / suite):
                for event in row["events"]:
                    result = build_example(tokenizer, row, event)
                    if result is None:
                        continue
                    category, score, payload = result
                    serial += 1
                    entry = (score, serial, payload)
                    heap = heaps[category]
                    if len(heap) < limit_per_category:
                        heapq.heappush(heap, entry)
                    elif entry[:2] > heap[0][:2]:
                        heapq.heapreplace(heap, entry)
    return {
        category: [
            payload
            for _, _, payload in sorted(
                heap,
                key=lambda item: (item[0], item[1]),
                reverse=True,
            )
        ]
        for category, heap in sorted(heaps.items())
    }


def write_markdown(
    path: Path,
    examples: dict[str, list[dict[str, Any]]],
) -> None:
    lines = ["# DEdit CE Future-Visibility Counterfactual Examples", ""]
    for category, rows in examples.items():
        lines.extend([f"## {category}", ""])
        for index, row in enumerate(rows, start=1):
            accepted = row["accepted_proposals"]
            lines.extend(
                [
                    (
                        f"### {index}. {row['suite']} round "
                        f"{row['round_index']}"
                    ),
                    "",
                    (
                        f"First rejection: `{row['first_rejection']}`; "
                        f"P2 BI/C: "
                        f"`{accepted['dedit_p2_explicit_bidir_common16']}`/"
                        f"`{accepted['dedit_p2_causal_common16']}`; "
                        f"P3 BI/C: "
                        f"`{accepted['dedit_p3_explicit_bidir_recursive_common16']}`/"
                        f"`{accepted['dedit_p3_causal_recursive_common16']}`."
                    ),
                    "",
                    "```text",
                    f"Context: {row['context_tail']}",
                    f"Target:  {row['canonical']['text']}",
                    (
                        "P1:      "
                        + row["proposals"]["dedit_p1_common16"]["text"]
                    ),
                    (
                        "P2 BI:   "
                        + row["proposals"][
                            "dedit_p2_explicit_bidir_common16"
                        ]["text"]
                    ),
                    (
                        "P2 C:    "
                        + row["proposals"][
                            "dedit_p2_causal_common16"
                        ]["text"]
                    ),
                    (
                        "P3 BI:   "
                        + row["proposals"][
                            "dedit_p3_explicit_bidir_recursive_common16"
                        ]["text"]
                    ),
                    (
                        "P3 C:    "
                        + row["proposals"][
                            "dedit_p3_causal_recursive_common16"
                        ]["text"]
                    ),
                    "```",
                    "",
                ]
            )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit-per-category", type=int, default=8)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.target,
        local_files_only=True,
    )
    examples = collect_examples(
        args.output_root,
        tokenizer,
        args.limit_per_category,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out_dir / "examples.json", examples)
    write_markdown(args.out_dir / "examples.md", examples)
    print(
        json.dumps(
            {category: len(rows) for category, rows in examples.items()},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
