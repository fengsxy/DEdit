#!/usr/bin/env python3
"""Summarize the Qwen3-8B CE W32 P1-P4 seven-suite evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
SUITES = [
    "gsm8k",
    "math500",
    "aime25",
    "humaneval",
    "mbpp",
    "livecodebench",
    "mt-bench",
]
MODEL_KEY = "ce_w32"
PASSES = [1, 2, 3, 4]
METRICS = [
    "tau",
    "accepted_drafts",
    "draft_acceptance_rate",
    "baseline_tok_s",
    "spec_tok_s",
    "speedup",
    "ms_per_step",
    "exact_match_rate",
]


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


def metrics_from_rows(rows: list[dict]) -> dict:
    if not rows:
        raise RuntimeError("cannot summarize empty rows")
    response_taus = [
        statistics.mean(int(value) for value in row["acceptance_lengths"])
        for row in rows
    ]
    accepted = sum(
        int(value) - 1
        for row in rows
        for value in row["acceptance_lengths"]
    )
    proposed = sum(
        int(row["k_draft"]) * len(row["acceptance_lengths"])
        for row in rows
    )
    baseline_tpot = statistics.mean(
        float(row["baseline_tpot_s"]) for row in rows
    )
    spec_tpot = statistics.mean(float(row["spec_tpot_s"]) for row in rows)
    return {
        "responses": len(rows),
        "tau": statistics.mean(response_taus),
        "accepted_drafts": statistics.mean(response_taus) - 1.0,
        "draft_acceptance_rate": accepted / proposed,
        "baseline_tok_s": 1.0 / baseline_tpot,
        "spec_tok_s": 1.0 / spec_tpot,
        "speedup": baseline_tpot / spec_tpot,
        "exact_match_rate": statistics.mean(
            1.0 if row["output_matches_baseline"] else 0.0
            for row in rows
        ),
        "ms_per_step": 1000.0
        * sum(
            float(row["spec_tpot_s"]) * int(row["spec_output_tokens"])
            for row in rows
        )
        / sum(int(row["target_verifications"]) for row in rows),
    }


def mean_metrics(rows: list[dict]) -> dict:
    return {
        metric: statistics.mean(float(row[metric]) for row in rows)
        for metric in METRICS
    }


def compare_metrics(candidate: dict, reference: dict) -> dict:
    return {
        "delta_tau": candidate["tau"] - reference["tau"],
        "relative_tau": candidate["tau"] / reference["tau"] - 1.0,
        "acceptance_rate_pp": 100.0
        * (
            candidate["draft_acceptance_rate"]
            - reference["draft_acceptance_rate"]
        ),
        "relative_spec_tok_s": (
            candidate["spec_tok_s"] / reference["spec_tok_s"] - 1.0
        ),
        "relative_speedup": (
            candidate["speedup"] / reference["speedup"] - 1.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--run-kind", choices=["screen", "full"], required=True
    )
    args = parser.parse_args()

    models = read_json(HERE / "models.json")
    model = models[MODEL_KEY]
    branch = args.output_root / args.run_kind
    replicates = [None] if args.run_kind == "screen" else ["a", "b"]
    suite_metrics = {}
    replicate_inputs = {
        passes: {replicate: [] for replicate in ("a", "b")}
        for passes in PASSES
    }
    result_files = []
    pair_results = []

    for suite in SUITES:
        suite_dir = branch / suite
        baseline = suite_dir / "baseline.jsonl"
        if not baseline.is_file():
            raise FileNotFoundError(baseline)
        baseline_summary = baseline.with_suffix(".summary.json")
        if not baseline_summary.is_file():
            raise FileNotFoundError(baseline_summary)
        result_files.extend([baseline, baseline_summary])
        suite_metrics[suite] = {}
        for passes in PASSES:
            mode = f"pass{passes}"
            pooled_rows = []
            replicate_metrics = {}
            for replicate in replicates:
                suffix = f"_{replicate}" if replicate else ""
                raw = suite_dir / MODEL_KEY / f"{mode}{suffix}.jsonl"
                summary_path = raw.with_suffix(".summary.json")
                summary = read_json(summary_path)
                expected_summary = {
                    "model": MODEL_KEY,
                    "decode_mode": mode,
                    "num_draft_passes": passes,
                    "block_size": 32,
                    "k_draft": 31,
                    "pass1_cuda_graph": passes == 1,
                    "gtp_cuda_graph": passes >= 2,
                }
                for name, expected in expected_summary.items():
                    if summary.get(name) != expected:
                        raise RuntimeError(
                            f"{summary_path}: {name}="
                            f"{summary.get(name)!r} != {expected!r}"
                        )
                current_rows = read_rows(raw)
                if any(
                    bool(row["output_matches_baseline"])
                    != (
                        row["spec_output_sha256"]
                        == row["baseline_output_sha256"]
                    )
                    for row in current_rows
                ):
                    raise RuntimeError(
                        f"{raw}: baseline-match metadata is inconsistent"
                    )
                current = metrics_from_rows(current_rows)
                pooled_rows.extend(current_rows)
                result_files.extend([raw, summary_path])
                if replicate:
                    replicate_metrics[replicate] = current
                    replicate_inputs[passes][replicate].append(current)
            pooled = metrics_from_rows(pooled_rows)
            if replicate_metrics:
                pooled["replicates"] = replicate_metrics
                pooled["relative_spec_tok_s_b_vs_a"] = (
                    replicate_metrics["b"]["spec_tok_s"]
                    / replicate_metrics["a"]["spec_tok_s"]
                    - 1.0
                )
            suite_metrics[suite][mode] = pooled

        if args.run_kind == "screen":
            for reference, candidate in ((1, 2), (2, 3), (3, 4)):
                path = (
                    suite_dir
                    / "comparisons"
                    / f"pass{candidate}_vs_pass{reference}.json"
                )
                pair_results.append(read_json(path))
                result_files.append(path)
        else:
            for passes in PASSES:
                path = (
                    suite_dir
                    / "comparisons"
                    / f"pass{passes}_b_vs_a.json"
                )
                pair_results.append(read_json(path))
                result_files.append(path)
            for replicate in ("a", "b"):
                for reference, candidate in ((1, 2), (2, 3), (3, 4)):
                    path = (
                        suite_dir
                        / "comparisons"
                        / (
                            f"pass{candidate}_vs_pass{reference}_"
                            f"{replicate}.json"
                        )
                    )
                    pair_results.append(read_json(path))
                    result_files.append(path)

    macro = {
        f"pass{passes}": mean_metrics(
            [suite_metrics[suite][f"pass{passes}"] for suite in SUITES]
        )
        for passes in PASSES
    }
    macro_replicates = {}
    replicate_drift = {}
    if args.run_kind == "full":
        macro_replicates = {
            f"pass{passes}": {
                replicate: mean_metrics(replicate_inputs[passes][replicate])
                for replicate in ("a", "b")
            }
            for passes in PASSES
        }
        replicate_drift = {
            f"pass{passes}": (
                macro_replicates[f"pass{passes}"]["b"]["spec_tok_s"]
                / macro_replicates[f"pass{passes}"]["a"]["spec_tok_s"]
                - 1.0
            )
            for passes in PASSES
        }

    comparisons = {
        f"pass{candidate}_vs_pass{reference}": compare_metrics(
            macro[f"pass{candidate}"], macro[f"pass{reference}"]
        )
        for reference, candidate in ((1, 2), (2, 3), (3, 4))
    }
    positive_suite_counts = {
        label: {
            "tau": sum(
                suite_metrics[suite][label.split("_vs_")[0]]["tau"]
                > suite_metrics[suite][label.split("_vs_")[1]]["tau"]
                for suite in SUITES
            ),
            "spec_tok_s": sum(
                suite_metrics[suite][label.split("_vs_")[0]]["spec_tok_s"]
                > suite_metrics[suite][label.split("_vs_")[1]]["spec_tok_s"]
                for suite in SUITES
            ),
        }
        for label in comparisons
    }
    output_parity = all(
        int(pair["input_matches"]) == int(pair["responses"])
        and int(pair["output_matches"]) == int(pair["responses"])
        for pair in pair_results
    )
    if not output_parity:
        raise RuntimeError("P1-P4 input or final-output parity failed")

    result = {
        "status": "screened" if args.run_kind == "screen" else "evaluated",
        "protocol": {
            "method": "DEdit 5L CE Qwen3-8B",
            "checkpoint": model["checkpoint"],
            "role": model["role"],
            "training_objective": "all-token P1/P2 CE",
            "block_size": model["window"],
            "k_draft": model["k_draft"],
            "decode_modes": ["pass1", "pass2", "pass3", "pass4"],
            "run_kind": args.run_kind,
            "suites": SUITES,
            "cuda_graph_scope": {
                "pass1": "one-pass drafter forward, lm_head, and argmax",
                "pass2_to_pass4": (
                    "all requested drafter passes plus token-canvas glue"
                ),
            },
            "target_verifier": "eager",
            "target_verifications_per_round": 1,
            "baseline_timing": "fresh target-only run in same suite allocation",
            "temperature": 0,
            "enable_thinking": False,
            "max_new_tokens": 128 if args.run_kind == "screen" else 2048,
            "timing_repeats": len(replicates),
            "full_arm_order": [
                "pass1_a",
                "pass2_a",
                "pass3_a",
                "pass4_a",
                "pass4_b",
                "pass3_b",
                "pass2_b",
                "pass1_b",
            ],
        },
        "macro": macro,
        "macro_replicates": macro_replicates,
        "replicate_drift": replicate_drift,
        "comparisons": comparisons,
        "positive_suite_counts": positive_suite_counts,
        "suite_metrics": suite_metrics,
        "all_inputs_and_outputs_match": output_parity,
    }

    json_name = (
        "screen_summary.json" if args.run_kind == "screen" else "summary.json"
    )
    md_name = (
        "screen_summary.md" if args.run_kind == "screen" else "summary.md"
    )
    json_path = args.output_root / json_name
    json_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result_files.append(json_path)

    lines = [
        "# DEdit CE Qwen3-8B W32 P1-P4",
        "",
        "| Pass | Tau | Accepted drafts | Acceptance | tok/s | Speedup |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for passes in PASSES:
        row = macro[f"pass{passes}"]
        lines.append(
            f"| P{passes} | {row['tau']:.4f} | "
            f"{row['accepted_drafts']:.4f} | "
            f"{row['draft_acceptance_rate']:.2%} | "
            f"{row['spec_tok_s']:.2f} | {row['speedup']:.4f}x |"
        )
    lines.extend(
        [
            "",
            "| Comparison | Tau | Acceptance | tok/s | Positive suites |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, row in comparisons.items():
        positive = positive_suite_counts[label]
        lines.append(
            f"| {label.replace('_', ' ')} | "
            f"{row['relative_tau']:+.2%} | "
            f"{row['acceptance_rate_pp']:+.2f} pp | "
            f"{row['relative_spec_tok_s']:+.2%} | "
            f"{positive['tau']}/7 tau, {positive['spec_tok_s']}/7 speed |"
        )
    if args.run_kind == "full":
        lines.extend(
            [
                "",
                "| Pass | Repeat A tok/s | Repeat B tok/s | B vs A |",
                "|---|---:|---:|---:|",
            ]
        )
        for passes in PASSES:
            reps = macro_replicates[f"pass{passes}"]
            lines.append(
                f"| P{passes} | {reps['a']['spec_tok_s']:.2f} | "
                f"{reps['b']['spec_tok_s']:.2f} | "
                f"{replicate_drift[f'pass{passes}']:+.2%} |"
            )
    lines.extend(
        [
            "",
            f"Input and final-output parity: `{output_parity}`.",
            "",
            (
                "P1 uses one-pass drafter-CG; P2-P4 use recursive "
                "multipass drafter-CG; target verification remains eager."
            ),
            "",
        ]
    )
    md_path = args.output_root / md_name
    md_path.write_text("\n".join(lines), encoding="utf-8")
    result_files.append(md_path)

    manifest_name = (
        "SCREEN_RESULTS.sha256"
        if args.run_kind == "screen"
        else "RESULTS.sha256"
    )
    manifest_path = args.output_root / manifest_name
    manifest_path.write_text(
        "".join(
            f"{sha256_file(path)}  {path}\n"
            for path in sorted(set(result_files))
        ),
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
