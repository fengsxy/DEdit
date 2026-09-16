#!/usr/bin/env python3
"""Aggregate fixed-weight future-visibility counterfactual traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from trace_utils import atomic_write_json, sha256_file


COMMON_PROPOSALS = 16
GENERAL_SUITES = (
    "gsm8k",
    "math500",
    "aime25",
    "humaneval",
    "mbpp",
    "livecodebench",
    "mt-bench",
)
CAMPAIGNS = {
    "general": ("general_full", GENERAL_SUITES),
    "reasoning_summary": (
        "reasoning_summary_n1000",
        ("structured_reasoning_summary",),
    ),
    "explicit_patch": (
        "explicit_patch_n1000",
        ("explicit_patch",),
    ),
}
SUMMARY_DELIMITER = re.compile(r"\nSummary:[ \t]*\n")
FIELDS = (
    "matching_c1",
    "accepted_a1",
    "gap_g1",
    "domino",
    "bidir_p2",
    "explicit_bidir_p2",
    "causal_p2",
    "delta_p2_bidir_minus_causal",
    "delta_p2_native_minus_explicit_bidir",
    "bidir_p3",
    "explicit_bidir_p3",
    "causal_recursive_p3",
    "delta_p3_bidir_minus_causal",
    "delta_p3_native_minus_explicit_bidir",
    "delta_p3_native_minus_causal",
    "delta_p3_causal_minus_domino",
    "delta_p3_bidir_minus_domino",
)
REFERENCE_TASK_TABLE = {
    "general": {
        "matching_c1": 6.311,
        "accepted_a1": 4.329,
        "gap_g1": 1.982,
        "domino": 5.168,
        "bidir_p3": 5.482,
        "delta_p3_bidir_minus_domino": 0.313,
    },
    "reasoning": {
        "matching_c1": 4.776,
        "accepted_a1": 2.799,
        "gap_g1": 1.976,
        "domino": 3.260,
        "bidir_p3": 3.623,
        "delta_p3_bidir_minus_domino": 0.363,
    },
    "summary": {
        "matching_c1": 5.329,
        "accepted_a1": 3.177,
        "gap_g1": 2.152,
        "domino": 3.756,
        "bidir_p3": 4.143,
        "delta_p3_bidir_minus_domino": 0.387,
    },
    "explicit_patch": {
        "matching_c1": 10.577,
        "accepted_a1": 7.447,
        "gap_g1": 3.130,
        "domino": 8.560,
        "bidir_p3": 10.727,
        "delta_p3_bidir_minus_domino": 2.167,
    },
}


def token_hash(token_ids: list[int]) -> str:
    payload = ",".join(str(int(token_id)) for token_id in token_ids)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def load_shard_rows(output_dir: Path) -> Iterable[dict[str, Any]]:
    validation_path = output_dir / "validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if validation.get("complete") is not True:
        raise RuntimeError(f"{validation_path}: validation is incomplete")
    for relative, expected in validation["shard_sha256"].items():
        path = output_dir / relative
        if sha256_file(path) != expected:
            raise RuntimeError(f"{path}: shard hash drifted")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def structured_summary_boundary(tokenizer, output_ids: list[int]) -> int | None:
    text = tokenizer.decode(output_ids, skip_special_tokens=True)
    matches = list(SUMMARY_DELIMITER.finditer(text))
    if len(matches) != 1 or not text.startswith("Reasoning:\n"):
        return None
    prefix = text[: matches[0].end()]
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    if output_ids[: len(prefix_ids)] != prefix_ids:
        return None
    return len(prefix_ids)


def event_stage(
    event: dict[str, Any],
    summary_boundary: int | None,
) -> str | None:
    if summary_boundary is None:
        return None
    start = int(event["generated_offset"])
    emission = event["trajectory_emission"]
    end = start + int(emission["emitted"]) + int(
        emission.get("terminal_bonus_emitted", False)
    )
    if end <= summary_boundary:
        return "reasoning"
    if start >= summary_boundary:
        return "summary"
    return "crossing"


def accepted_prefix(proposal: list[int], canonical: list[int]) -> int:
    accepted = 0
    for proposal_id, canonical_id in zip(proposal, canonical):
        if proposal_id != canonical_id:
            break
        accepted += 1
    return accepted


def compact_round(
    row: dict[str, Any],
    event: dict[str, Any],
    task_slice: str,
) -> dict[str, Any]:
    output_ids = [int(value) for value in row["output_token_ids"]]
    offset = int(event["generated_offset"])
    canonical = output_ids[
        offset + 1 : offset + 1 + COMMON_PROPOSALS
    ]
    p1 = [
        int(value)
        for value in event["arms"]["dedit_p1_common16"]["proposal_ids"]
    ]
    if len(p1) != COMMON_PROPOSALS:
        raise RuntimeError("P1 common proposal length drifted")

    eligible = len(canonical) == COMMON_PROPOSALS
    a1 = accepted_prefix(p1, canonical) if eligible else None
    c1 = (
        sum(left == right for left, right in zip(p1, canonical))
        if eligible
        else None
    )
    g1 = c1 - a1 if c1 is not None and a1 is not None else None
    proposals = {
        arm: [
            int(value)
            for value in event["arms"][arm]["proposal_ids"]
        ]
        for arm in (
            "domino_causal_common16",
            "dedit_p2_common16",
            "dedit_p2_explicit_bidir_common16",
            "dedit_p2_causal_common16",
            "dedit_p3_common16",
            "dedit_p3_explicit_bidir_recursive_common16",
            "dedit_p3_causal_recursive_common16",
        )
    }
    for arm, proposal in proposals.items():
        if len(proposal) != COMMON_PROPOSALS:
            raise RuntimeError(f"{arm} common proposal length drifted")
    domino = (
        accepted_prefix(
            proposals["domino_causal_common16"],
            canonical,
        )
        if eligible
        else None
    )
    p2_bidir = (
        accepted_prefix(proposals["dedit_p2_common16"], canonical)
        if eligible
        else None
    )
    p2_causal = (
        accepted_prefix(
            proposals["dedit_p2_causal_common16"],
            canonical,
        )
        if eligible
        else None
    )
    p2_explicit_bidir = (
        accepted_prefix(
            proposals["dedit_p2_explicit_bidir_common16"],
            canonical,
        )
        if eligible
        else None
    )
    p3_bidir = (
        accepted_prefix(proposals["dedit_p3_common16"], canonical)
        if eligible
        else None
    )
    p3_causal = (
        accepted_prefix(
            proposals["dedit_p3_causal_recursive_common16"],
            canonical,
        )
        if eligible
        else None
    )
    p3_explicit_bidir = (
        accepted_prefix(
            proposals["dedit_p3_explicit_bidir_recursive_common16"],
            canonical,
        )
        if eligible
        else None
    )
    rejected = eligible and a1 < COMMON_PROPOSALS
    return {
        "campaign": row["manifest_key"],
        "suite": row["suite"],
        "task_slice": task_slice,
        "manifest_position": int(row["manifest_position"]),
        "original_index": int(row["original_index"]),
        "turn_index": int(row["turn_index"]),
        "round_index": int(event["round_index"]),
        "cluster": (
            row["manifest_key"],
            row["suite"],
            int(row["manifest_position"]),
            int(row["original_index"]),
            int(row["turn_index"]),
        ),
        "eligible_full_canonical_window": eligible,
        "canonical_positions": len(canonical),
        "matching_c1": c1,
        "accepted_a1": a1,
        "gap_g1": g1,
        "domino": domino,
        "bidir_p2": p2_bidir,
        "explicit_bidir_p2": p2_explicit_bidir,
        "causal_p2": p2_causal,
        "delta_p2_bidir_minus_causal": (
            p2_explicit_bidir - p2_causal if eligible else None
        ),
        "delta_p2_native_minus_explicit_bidir": (
            p2_bidir - p2_explicit_bidir if eligible else None
        ),
        "bidir_p3": p3_bidir,
        "explicit_bidir_p3": p3_explicit_bidir,
        "causal_recursive_p3": p3_causal,
        "delta_p3_bidir_minus_causal": (
            p3_explicit_bidir - p3_causal if eligible else None
        ),
        "delta_p3_native_minus_explicit_bidir": (
            p3_bidir - p3_explicit_bidir if eligible else None
        ),
        "delta_p3_native_minus_causal": (
            p3_bidir - p3_causal if eligible else None
        ),
        "delta_p3_causal_minus_domino": (
            p3_causal - domino if eligible else None
        ),
        "delta_p3_bidir_minus_domino": (
            p3_bidir - domino if eligible else None
        ),
        "first_rejection": a1 if rejected else None,
        "p2_bidir_repairs_first_error": (
            p2_explicit_bidir > a1 if rejected else None
        ),
        "p2_causal_repairs_first_error": (
            p2_causal > a1 if rejected else None
        ),
        "p3_bidir_repairs_first_error": (
            p3_explicit_bidir > a1 if rejected else None
        ),
        "p3_causal_repairs_first_error": (
            p3_causal > a1 if rejected else None
        ),
        "p2_bidir_corrupts_accepted_prefix": (
            p2_explicit_bidir < a1 if rejected else None
        ),
        "p2_causal_corrupts_accepted_prefix": (
            p2_causal < a1 if rejected else None
        ),
        "p3_bidir_corrupts_accepted_prefix": (
            p3_explicit_bidir < a1 if rejected else None
        ),
        "p3_causal_corrupts_accepted_prefix": (
            p3_causal < a1 if rejected else None
        ),
    }


def collect_rounds(
    output_root: Path,
    tokenizer,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rounds: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}
    seen_records = set()
    for manifest_key, (campaign, suites) in CAMPAIGNS.items():
        campaign_records = 0
        campaign_rounds = 0
        campaign_eligible = 0
        format_valid = 0
        crossing_rounds = 0
        for suite in suites:
            output_dir = output_root / campaign / suite
            for row in load_shard_rows(output_dir):
                record_key = row["record_key"]
                if record_key in seen_records:
                    raise RuntimeError(f"duplicate record key {record_key}")
                seen_records.add(record_key)
                if token_hash(row["output_token_ids"]) != row["output_sha256"]:
                    raise RuntimeError(f"{record_key}: output hash drifted")
                campaign_records += 1

                boundary = None
                if manifest_key == "reasoning_summary":
                    boundary = structured_summary_boundary(
                        tokenizer,
                        [int(value) for value in row["output_token_ids"]],
                    )
                    format_valid += int(boundary is not None)
                for event in row["events"]:
                    if manifest_key == "general":
                        stage = "general"
                    elif manifest_key == "explicit_patch":
                        stage = "explicit_patch"
                    else:
                        stage = event_stage(event, boundary)
                        if stage == "crossing":
                            crossing_rounds += 1
                            continue
                        if stage is None:
                            continue
                    compact = compact_round(row, event, stage)
                    rounds.append(compact)
                    campaign_rounds += 1
                    campaign_eligible += int(
                        compact["eligible_full_canonical_window"]
                    )
        coverage[manifest_key] = {
            "records": campaign_records,
            "classified_rounds": campaign_rounds,
            "full_canonical_window_rounds": campaign_eligible,
            "excluded_censored_rounds": campaign_rounds - campaign_eligible,
            "structured_format_valid_records": (
                format_valid
                if manifest_key == "reasoning_summary"
                else None
            ),
            "structured_crossing_rounds": (
                crossing_rounds
                if manifest_key == "reasoning_summary"
                else None
            ),
        }
    return rounds, coverage


def mean_fields(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        raise RuntimeError("cannot average an empty row set")
    return {
        field: statistics.fmean(float(row[field]) for row in rows)
        for field in FIELDS
    }


def repair_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rejected = [row for row in rows if row["first_rejection"] is not None]
    if not rejected:
        return {"first_rejection_rounds": 0}
    boolean_fields = (
        "p2_bidir_repairs_first_error",
        "p2_causal_repairs_first_error",
        "p3_bidir_repairs_first_error",
        "p3_causal_repairs_first_error",
        "p2_bidir_corrupts_accepted_prefix",
        "p2_causal_corrupts_accepted_prefix",
        "p3_bidir_corrupts_accepted_prefix",
        "p3_causal_corrupts_accepted_prefix",
    )
    return {
        "first_rejection_rounds": len(rejected),
        **{
            f"{field}_rate": statistics.fmean(
                float(row[field]) for row in rejected
            )
            for field in boolean_fields
        },
        "p2_bidir_only_repair_rate": statistics.fmean(
            float(
                row["p2_bidir_repairs_first_error"]
                and not row["p2_causal_repairs_first_error"]
            )
            for row in rejected
        ),
        "p2_causal_only_repair_rate": statistics.fmean(
            float(
                row["p2_causal_repairs_first_error"]
                and not row["p2_bidir_repairs_first_error"]
            )
            for row in rejected
        ),
    }


def task_table(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        row for row in rounds if row["eligible_full_canonical_window"]
    ]
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_slice[row["task_slice"]].append(row)
        if row["task_slice"] == "general":
            by_suite[row["suite"]].append(row)

    suite_means = {
        suite: {
            "rounds": len(by_suite[suite]),
            **mean_fields(by_suite[suite]),
            "repair": repair_stats(by_suite[suite]),
        }
        for suite in GENERAL_SUITES
    }
    general_macro = {
        field: statistics.fmean(
            suite_means[suite][field] for suite in GENERAL_SUITES
        )
        for field in FIELDS
    }
    table = {
        "general": {
            "aggregation": "macro mean over seven suite-level round means",
            "rounds": sum(len(by_suite[suite]) for suite in GENERAL_SUITES),
            "response_clusters": len(
                {
                    row["cluster"]
                    for row in by_slice["general"]
                }
            ),
            **general_macro,
            "repair": repair_stats(by_slice["general"]),
        },
        "reasoning": {
            "aggregation": "round mean on marker-classified reasoning rounds",
            "rounds": len(by_slice["reasoning"]),
            "response_clusters": len(
                {row["cluster"] for row in by_slice["reasoning"]}
            ),
            **mean_fields(by_slice["reasoning"]),
            "repair": repair_stats(by_slice["reasoning"]),
        },
        "summary": {
            "aggregation": "round mean on marker-classified summary rounds",
            "rounds": len(by_slice["summary"]),
            "response_clusters": len(
                {row["cluster"] for row in by_slice["summary"]}
            ),
            **mean_fields(by_slice["summary"]),
            "repair": repair_stats(by_slice["summary"]),
        },
        "explicit_patch": {
            "aggregation": "round mean",
            "rounds": len(by_slice["explicit_patch"]),
            "response_clusters": len(
                {row["cluster"] for row in by_slice["explicit_patch"]}
            ),
            **mean_fields(by_slice["explicit_patch"]),
            "repair": repair_stats(by_slice["explicit_patch"]),
        },
    }
    return {
        "rows": table,
        "general_suite_means": suite_means,
        "eligibility": "rounds with 16 canonical future tokens available",
    }


def validate_reference_table(table: dict[str, Any]) -> dict[str, Any]:
    mismatches = []
    for task_slice, expected_fields in REFERENCE_TASK_TABLE.items():
        observed = table["rows"][task_slice]
        for field, expected in expected_fields.items():
            actual = float(observed[field])
            if f"{actual:.3f}" != f"{expected:.3f}":
                mismatches.append(
                    {
                        "task_slice": task_slice,
                        "field": field,
                        "expected_rounded": expected,
                        "actual": actual,
                    }
                )
    if mismatches:
        raise RuntimeError(
            "native CE task-table columns did not reproduce: "
            + json.dumps(mismatches, sort_keys=True)
        )
    return {
        "passed": True,
        "criterion": (
            "all six frozen native CE task-table columns reproduce "
            "at 3 decimals"
        ),
        "reference": REFERENCE_TASK_TABLE,
    }


def cluster_means(
    rows: list[dict[str, Any]],
    field: str,
) -> np.ndarray:
    grouped: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["cluster"]].append(
            float(row[field])
        )
    return np.asarray(
        [statistics.fmean(values) for values in grouped.values()],
        dtype=np.float64,
    )


def bootstrap_mean(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, list[float]]:
    if values.size == 0:
        raise RuntimeError("cannot bootstrap an empty cluster set")
    point = float(values.mean())
    if values.size == 1 or samples <= 0:
        return point, [point, point]
    rng = np.random.default_rng(seed)
    replicates = np.empty(samples, dtype=np.float64)
    batch = 256
    for start in range(0, samples, batch):
        stop = min(samples, start + batch)
        indices = rng.integers(
            0,
            values.size,
            size=(stop - start, values.size),
        )
        replicates[start:stop] = values[indices].mean(axis=1)
    return point, [
        float(value)
        for value in np.quantile(replicates, (0.025, 0.975))
    ]


def visibility_analysis(
    rounds: list[dict[str, Any]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    general = [
        row
        for row in rounds
        if row["task_slice"] == "general"
        and row["eligible_full_canonical_window"]
    ]
    rejected = [
        row for row in general if int(row["accepted_a1"]) < COMMON_PROPOSALS
    ]
    no_rejection = [
        row for row in general if int(row["accepted_a1"]) == COMMON_PROPOSALS
    ]
    bins = []
    for gap in range(COMMON_PROPOSALS):
        selected = [
            row for row in rejected if int(row["gap_g1"]) == gap
        ]
        if not selected:
            continue
        p2_point, p2_interval = bootstrap_mean(
            cluster_means(selected, "delta_p2_bidir_minus_causal"),
            samples=bootstrap_samples,
            seed=bootstrap_seed + gap,
        )
        p3_point, p3_interval = bootstrap_mean(
            cluster_means(selected, "delta_p3_bidir_minus_causal"),
            samples=bootstrap_samples,
            seed=bootstrap_seed + 100 + gap,
        )
        bins.append(
            {
                "gap_tokens": gap,
                "rounds": len(selected),
                "share_all_rounds": len(selected) / len(general),
                "response_clusters": len(
                    {row["cluster"] for row in selected}
                ),
                "p2_cluster_mean_bidir_minus_causal": p2_point,
                "p2_cluster_bootstrap_95ci": p2_interval,
                "p2_round_mean_bidir_minus_causal": statistics.fmean(
                    row["delta_p2_bidir_minus_causal"]
                    for row in selected
                ),
                "p3_cluster_mean_bidir_minus_causal": p3_point,
                "p3_cluster_bootstrap_95ci": p3_interval,
                "p3_round_mean_bidir_minus_causal": statistics.fmean(
                    row["delta_p3_bidir_minus_causal"]
                    for row in selected
                ),
            }
        )
    p2_point, p2_interval = bootstrap_mean(
        cluster_means(general, "delta_p2_bidir_minus_causal"),
        samples=bootstrap_samples,
        seed=bootstrap_seed + 100,
    )
    p3_point, p3_interval = bootstrap_mean(
        cluster_means(general, "delta_p3_bidir_minus_causal"),
        samples=bootstrap_samples,
        seed=bootstrap_seed + 200,
    )
    return {
        "proposal_tokens": COMMON_PROPOSALS,
        "eligible_rounds": len(general),
        "response_clusters": len({row["cluster"] for row in general}),
        "first_rejection_rounds": len(rejected),
        "no_rejection_rounds": len(no_rejection),
        "no_rejection_share": len(no_rejection) / len(general),
        "p2_overall_cluster_mean_bidir_minus_causal": p2_point,
        "p2_overall_cluster_bootstrap_95ci": p2_interval,
        "p2_overall_round_mean_bidir_minus_causal": statistics.fmean(
            row["delta_p2_bidir_minus_causal"] for row in general
        ),
        "p3_overall_cluster_mean_bidir_minus_causal": p3_point,
        "p3_overall_cluster_bootstrap_95ci": p3_interval,
        "p3_overall_round_mean_bidir_minus_causal": statistics.fmean(
            row["delta_p3_bidir_minus_causal"] for row in general
        ),
        "p3_wins": {
            "bidirectional": sum(
                row["delta_p3_bidir_minus_causal"] > 0
                for row in general
            ),
            "causal": sum(
                row["delta_p3_bidir_minus_causal"] < 0
                for row in general
            ),
            "tie": sum(
                row["delta_p3_bidir_minus_causal"] == 0
                for row in general
            ),
        },
        "repair": repair_stats(general),
        "bins": bins,
        "bootstrap": {
            "unit": "response",
            "samples": bootstrap_samples,
            "seed": bootstrap_seed,
        },
    }


def write_visibility_csv(
    path: Path,
    analysis: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "gap_tokens",
        "rounds",
        "share_all_rounds",
        "response_clusters",
        "p2_cluster_mean_bidir_minus_causal",
        "p2_cluster_ci_low",
        "p2_cluster_ci_high",
        "p2_round_mean_bidir_minus_causal",
        "p3_cluster_mean_bidir_minus_causal",
        "p3_cluster_ci_low",
        "p3_cluster_ci_high",
        "p3_round_mean_bidir_minus_causal",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in analysis["bins"]:
            writer.writerow(
                {
                    **{
                        field: row[field]
                        for field in fields
                        if field in row
                    },
                    "p2_cluster_ci_low": row[
                        "p2_cluster_bootstrap_95ci"
                    ][0],
                    "p2_cluster_ci_high": row[
                        "p2_cluster_bootstrap_95ci"
                    ][1],
                    "p3_cluster_ci_low": row[
                        "p3_cluster_bootstrap_95ci"
                    ][0],
                    "p3_cluster_ci_high": row[
                        "p3_cluster_bootstrap_95ci"
                    ][1],
                }
            )


def latex_rows(table: dict[str, Any]) -> str:
    labels = (
        ("general", "General (7-suite avg.)"),
        ("reasoning", "Reasoning"),
        ("summary", "Summary"),
        ("explicit_patch", "Explicit patch"),
    )
    lines = []
    for key, label in labels:
        row = table["rows"][key]
        lines.append(
            f"{label:<22} & {row['matching_c1']:.3f} "
            f"& {row['accepted_a1']:.3f} & {row['gap_g1']:.3f} "
            f"& {row['domino']:.3f} "
            f"& {row['bidir_p3']:.3f} "
            f"& {row['explicit_bidir_p3']:.3f} "
            f"& {row['causal_recursive_p3']:.3f} "
            f"& {row['delta_p3_bidir_minus_causal']:+.3f} "
            f"& {row['delta_p3_causal_minus_domino']:+.3f} \\\\"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260817)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.target, local_files_only=True
    )
    rounds, coverage = collect_rounds(args.output_root, tokenizer)
    table = task_table(rounds)
    reference_reproduction = validate_reference_table(table)
    visibility = visibility_analysis(
        rounds,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    payload = {
        "schema_version": 1,
        "complete": True,
        "comparison": (
            "same DEdit W32 CE-only checkpoint with explicit "
            "all-visible versus explicit causal edit-pass visibility"
        ),
        "common_proposals": COMMON_PROPOSALS,
        "acceptance_reference": (
            "contiguous prefix against the shared DEdit P3 trajectory tokens"
        ),
        "coverage": coverage,
        "task_table": table,
        "reference_task_table_reproduction": reference_reproduction,
        "visibility_analysis": visibility,
        "claim_boundary": (
            "Fixed-weight, matched-SDPA-mask-path inference intervention on "
            "identical P1 states and native bidirectional P3 trajectories. "
            "Aggregate effects can still include train-test topology shift "
            "because the checkpoint was trained with bidirectional editing."
        ),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out_dir / "analysis.json", payload)
    write_visibility_csv(
        args.out_dir / "future_visibility_by_stranded_gap.csv",
        visibility,
    )
    (args.out_dir / "table_rows.tex").write_text(
        latex_rows(table), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "coverage": coverage,
                "table_rows": table["rows"],
                "visibility": {
                    key: value
                    for key, value in visibility.items()
                    if key != "bins"
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
