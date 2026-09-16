#!/usr/bin/env python3
"""Summarize the matched 5L full-set token-CE 2x2 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


FULL_SUITES = [
    "gsm8k",
    "math500",
    "aime25",
    "humaneval",
    "mbpp",
    "livecodebench",
    "mt-bench",
]
METHODS = [
    "m2ce_full",
    "m2ce_minus_joint",
    "m2ce_minus_gt",
    "m2ce_minus_both",
]
REPLICATES = ["a", "b"]
LABELS = {
    "m2ce_full": ("Full", "+", "+"),
    "m2ce_minus_joint": ("- joint training", "-", "+"),
    "m2ce_minus_gt": ("- GT-Preserve", "+", "-"),
    "m2ce_minus_both": ("- both", "-", "-"),
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_tau(row: dict, field: str = "acceptance_lengths") -> float:
    return statistics.mean(int(value) for value in row[field])


def metrics(rows: list[dict], responses_per_repeat: int) -> dict:
    rounds = sum(len(row["acceptance_lengths"]) for row in rows)
    accepted = sum(
        int(value) - 1
        for row in rows
        for value in row["acceptance_lengths"]
    )
    baseline_tpot = statistics.mean(
        float(row["baseline_tpot_s"]) for row in rows
    )
    spec_tpot = statistics.mean(float(row["spec_tpot_s"]) for row in rows)
    return {
        "responses_per_repeat": responses_per_repeat,
        "timed_response_observations": len(rows),
        "tau": statistics.mean(row_tau(row) for row in rows),
        "pass1_tau": statistics.mean(
            row_tau(row, "pass1_acceptance_lengths") for row in rows
        ),
        "draft_acceptance_rate": accepted / (15 * rounds),
        "baseline_tok_s": 1.0 / baseline_tpot,
        "spec_tok_s": 1.0 / spec_tpot,
        "speedup": baseline_tpot / spec_tpot,
        "exact_match_rate": statistics.mean(
            1.0 if row["output_matches_baseline"] else 0.0
            for row in rows
        ),
    }


def summarize_smoke(output_root: Path) -> tuple[dict, list[Path]]:
    suite = "gsm8k"
    cells = {}
    files = []
    graph_eager_parity = True
    for method in METHODS:
        branch = output_root / "smoke" / suite / method
        raw = branch / f"{method}_graph.jsonl"
        summary_path = raw.with_suffix(".summary.json")
        rows = read_rows(raw)
        eager = branch / f"{method}_eager.jsonl"
        eager_rows = read_rows(eager)
        comparison_path = branch / "graph_vs_eager.json"
        comparison = read_json(comparison_path)
        gate_path = output_root / "smoke_gates" / f"{method}.json"
        gate = read_json(gate_path)
        cells[method] = {
            "tau": row_tau(rows[0]),
            "output_matches_baseline": bool(rows[0]["output_matches_baseline"]),
            "eager_output_matches_baseline": bool(
                eager_rows[0]["output_matches_baseline"]
            ),
            "graph_eager_output_parity": (
                comparison["output_matches"] == comparison["responses"] == 1
            ),
            "gate_status": gate["status"],
        }
        graph_eager_parity &= cells[method]["graph_eager_output_parity"]
        files.extend(
            [
                raw,
                summary_path,
                eager,
                eager.with_suffix(".summary.json"),
                comparison_path,
                gate_path,
            ]
        )

    baseline_parity = all(
        cell["output_matches_baseline"]
        and cell["eager_output_matches_baseline"]
        and cell["gate_status"] == "smoke-passed"
        for cell in cells.values()
    )
    result = {
        "status": (
            "smoke-passed"
            if graph_eager_parity and baseline_parity
            else "failed"
        ),
        "protocol": {
            "suite": suite,
            "prompts": 1,
            "response_turns": 1,
            "max_new_tokens": 128,
            "methods": METHODS,
            "layers": 5,
            "graph_scope": (
                "5L proposal + separate 5L editor + token-canvas glue"
            ),
            "target_verifications_per_round": 1,
        },
        "cells": cells,
        "all_graph_eager_outputs_match": graph_eager_parity,
        "all_outputs_match_target_baseline": baseline_parity,
    }
    return result, files


def summarize_full(output_root: Path) -> tuple[dict, list[Path]]:
    branch = output_root / "full"
    suite_metrics: dict[str, dict[str, dict]] = {}
    result_files: list[Path] = []
    all_outputs_match = True
    repeat_trajectory_matches = 0
    repeat_trajectory_responses = 0

    for suite in FULL_SUITES:
        suite_dir = branch / suite
        suite_metrics[suite] = {}
        for method in METHODS:
            rows_by_replicate = {}
            summaries = {}
            combined = []
            for replicate in REPLICATES:
                raw = suite_dir / f"{method}_{replicate}.jsonl"
                summary_path = raw.with_suffix(".summary.json")
                rows_by_replicate[replicate] = read_rows(raw)
                summaries[replicate] = read_json(summary_path)
                combined.extend(rows_by_replicate[replicate])
                result_files.extend([raw, summary_path])
            responses = int(summaries["a"]["num_responses"])
            if int(summaries["b"]["num_responses"]) != responses:
                raise RuntimeError(f"{suite}/{method}: repeat count drift")
            cell = metrics(combined, responses)
            cell["replicates"] = {
                replicate: metrics(rows_by_replicate[replicate], responses)
                for replicate in REPLICATES
            }
            cell["replicate_b_vs_a_tau"] = (
                cell["replicates"]["b"]["tau"]
                - cell["replicates"]["a"]["tau"]
            )
            suite_metrics[suite][method] = cell

            repeat_path = suite_dir / f"{method}_b_vs_a.json"
            repeat = read_json(repeat_path)
            result_files.append(repeat_path)
            all_outputs_match &= (
                repeat["output_matches"] == repeat["responses"]
            )
            repeat_trajectory_matches += int(repeat["trajectory_matches"])
            repeat_trajectory_responses += int(repeat["responses"])

        for replicate in REPLICATES:
            for method in METHODS:
                comparison_path = (
                    suite_dir / f"{method}_vs_full_{replicate}.json"
                )
                comparison = read_json(comparison_path)
                result_files.append(comparison_path)
                all_outputs_match &= (
                    comparison["output_matches"] == comparison["responses"]
                )

    macro = {
        method: {
            metric: statistics.mean(
                suite_metrics[suite][method][metric]
                for suite in FULL_SUITES
            )
            for metric in (
                "tau",
                "pass1_tau",
                "draft_acceptance_rate",
                "spec_tok_s",
                "speedup",
                "exact_match_rate",
            )
        }
        for method in METHODS
    }
    full_tau = macro["m2ce_full"]["tau"]
    for method in METHODS:
        macro[method]["delta_tau_vs_full"] = (
            macro[method]["tau"] - full_tau
        )
    capture_repeat_drift = {
        method: {
            "macro_tau_a": statistics.mean(
                suite_metrics[suite][method]["replicates"]["a"]["tau"]
                for suite in FULL_SUITES
            ),
            "macro_tau_b": statistics.mean(
                suite_metrics[suite][method]["replicates"]["b"]["tau"]
                for suite in FULL_SUITES
            ),
        }
        for method in METHODS
    }
    for row in capture_repeat_drift.values():
        row["delta_tau_b_vs_a"] = row["macro_tau_b"] - row["macro_tau_a"]
    effects = {
        "joint_under_gt_preserve": (
            macro["m2ce_full"]["tau"]
            - macro["m2ce_minus_joint"]["tau"]
        ),
        "gt_preserve_under_joint": (
            macro["m2ce_full"]["tau"]
            - macro["m2ce_minus_gt"]["tau"]
        ),
        "factorial_interaction": (
            macro["m2ce_full"]["tau"]
            - macro["m2ce_minus_joint"]["tau"]
            - macro["m2ce_minus_gt"]["tau"]
            + macro["m2ce_minus_both"]["tau"]
        ),
    }
    response_turns = sum(
        suite_metrics[suite]["m2ce_full"]["responses_per_repeat"]
        for suite in FULL_SUITES
    )
    result = {
        "status": "evaluated",
        "protocol": {
            "comparison": "joint M2T supervision x GT-Preserve canvas",
            "objective": "weighted token CE per enabled branch",
            "suites": FULL_SUITES,
            "prompts_per_repeat": 3405,
            "response_turns_per_repeat": response_turns,
            "max_new_tokens": 2048,
            "temperature": 0,
            "enable_thinking": False,
            "block_size": 16,
            "k_draft": 15,
            "target_verifications_per_round": 1,
            "timing_repeats": 2,
            "drafter_layers": 5,
            "drafter_parameters": 537_427_200,
            "capture_schedule": (
                "two independent Full-CG captures (a,b) per method and suite"
            ),
            "cuda_graph_scope": (
                "frozen 5L proposal + separate 5L editor + token-canvas glue"
            ),
        },
        "macro": macro,
        "effects": effects,
        "capture_repeat_drift": capture_repeat_drift,
        "suite_metrics": suite_metrics,
        "all_cross_cell_and_repeat_outputs_match": all_outputs_match,
        "repeat_trajectory_matches": repeat_trajectory_matches,
        "repeat_trajectory_responses": repeat_trajectory_responses,
        "repeat_trajectory_match_rate": (
            repeat_trajectory_matches / repeat_trajectory_responses
        ),
        "repeat_trajectories_match": (
            repeat_trajectory_matches == repeat_trajectory_responses
        ),
        "evidence_boundary": (
            "Target-verified outputs must match across cells and repeats. "
            "Proposal trajectories may differ across independent Full-CG "
            "captures because padded-K BF16 reductions can flip borderline "
            "draft argmaxes; tau therefore pools the symmetric A/B captures "
            "and reports their drift."
        ),
    }
    if response_turns != 3485:
        raise RuntimeError(f"response count {response_turns} != 3485")
    if not all_outputs_match:
        raise RuntimeError("cross-cell or repeat target output parity failed")
    return result, result_files


def markdown(result: dict, run_kind: str) -> str:
    if run_kind == "smoke":
        lines = [
            "# 5L Token-CE 2x2 Full-Eval Smoke",
            "",
            f"Status: `{result['status']}`.",
            "",
            "| Variant | Graph tau | Baseline output match |",
            "|---|---:|---:|",
        ]
        for method in METHODS:
            label = LABELS[method][0]
            row = result["cells"][method]
            lines.append(
                f"| {label} | {row['tau']:.4f} | "
                f"{row['output_matches_baseline']} |"
            )
        lines.extend(
            [
                "",
                "All per-method graph/eager output parity: "
                f"`{result['all_graph_eager_outputs_match']}`.",
            ]
        )
        return "\n".join(lines) + "\n"

    macro = result["macro"]
    lines = [
        "# 5L Token-CE Training-Design 2x2 Full Evaluation",
        "",
        "Paper-standard protocol: seven complete suites, 3,405 prompts / "
        "3,485 response turns per repeat, greedy decoding, and a 2,048-token "
        "generation cap.",
        "",
        "| Variant | Joint | Canvas | tau | Delta tau |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        label, joint, canvas = LABELS[method]
        row = macro[method]
        delta = "-" if method == "m2ce_full" else (
            f"{row['delta_tau_vs_full']:+.4f}"
        )
        lines.append(
            f"| {label} | {joint} | {canvas} | "
            f"{row['tau']:.4f} | {delta} |"
        )
    lines.extend(
        [
            "",
            "| Effect | Delta tau |",
            "|---|---:|",
            "| Joint under GT-Preserve | "
            f"{result['effects']['joint_under_gt_preserve']:+.4f} |",
            "| GT-Preserve under joint training | "
            f"{result['effects']['gt_preserve_under_joint']:+.4f} |",
            "| Factorial interaction | "
            f"{result['effects']['factorial_interaction']:+.4f} |",
            "",
            "| Suite | Full | - joint | - GT-Preserve | - both |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for suite in FULL_SUITES:
        row = result["suite_metrics"][suite]
        lines.append(
            f"| {suite} | "
            f"{row['m2ce_full']['tau']:.4f} | "
            f"{row['m2ce_minus_joint']['tau']:.4f} | "
            f"{row['m2ce_minus_gt']['tau']:.4f} | "
            f"{row['m2ce_minus_both']['tau']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Cross-cell and repeat target-output parity: "
            f"`{result['all_cross_cell_and_repeat_outputs_match']}`.",
            "Same-cell repeat trajectory parity: "
            f"`{result['repeat_trajectories_match']}`.",
            "Repeat trajectory match rate: "
            f"`{result['repeat_trajectory_match_rate']:.2%}`.",
            "",
            result["evidence_boundary"],
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-kind", choices=["smoke", "full"], required=True)
    args = parser.parse_args()

    if args.run_kind == "smoke":
        result, result_files = summarize_smoke(args.output_root)
        prefix = "smoke_"
    else:
        result, result_files = summarize_full(args.output_root)
        prefix = ""

    json_path = args.output_root / f"{prefix}summary.json"
    markdown_path = args.output_root / f"{prefix}summary.md"
    json_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        markdown(result, args.run_kind), encoding="utf-8"
    )
    result_files.extend([json_path, markdown_path])

    manifest_name = (
        "SMOKE_RESULTS.sha256"
        if args.run_kind == "smoke"
        else "RESULTS.sha256"
    )
    checksum_path = args.output_root / manifest_name
    checksum_path.write_text(
        "".join(
            f"{sha256_file(path)}  {path.relative_to(args.output_root)}\n"
            for path in result_files
        ),
        encoding="utf-8",
    )
    print(markdown_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
