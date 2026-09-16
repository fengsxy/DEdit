#!/usr/bin/env python3
"""Validate one Qwen3-8B CE W32 P1-P4 drafter-CG result cell."""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent


def close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--decode-mode",
        choices=["pass1", "pass2", "pass3", "pass4"],
        required=True,
    )
    args = parser.parse_args()

    models = json.loads((HERE / "models.json").read_text())
    if args.model not in models:
        raise RuntimeError(f"unknown model: {args.model}")
    model = models[args.model]
    block_size = int(model["window"])
    k_draft = int(model["k_draft"])
    num_passes = int(args.decode_mode.removeprefix("pass"))
    pass1_graph = num_passes == 1
    multipass_graph = num_passes >= 2

    manifest = json.loads(args.manifest.read_text())
    suite_manifest = manifest["suites"][args.suite]
    expected_responses = sum(
        len(prompt["turns"]) for prompt in suite_manifest["prompts"]
    )
    expected_keys = collections.Counter(
        (
            int(prompt["original_index"]),
            turn_index,
            prompt["turns_sha256"],
        )
        for prompt in suite_manifest["prompts"]
        for turn_index, _ in enumerate(prompt["turns"])
    )

    with args.output.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    summary_path = args.output.with_suffix(".summary.json")
    summary = json.loads(summary_path.read_text())
    if len(rows) != expected_responses:
        raise RuntimeError(
            f"{args.output}: {len(rows)} responses != {expected_responses}"
        )
    observed_keys = collections.Counter(
        (
            int(row["original_index"]),
            int(row["turn_index"]),
            row["turns_sha256"],
        )
        for row in rows
    )
    if observed_keys != expected_keys:
        raise RuntimeError(f"{args.output}: response keys differ from manifest")

    expected_summary = {
        "model": args.model,
        "display": model["display"],
        "suite": args.suite,
        "decode_mode": args.decode_mode,
        "num_draft_passes": num_passes,
        "num_responses": expected_responses,
        "prompt_set_sha256": suite_manifest["prompt_set_sha256"],
        "block_size": block_size,
        "k_draft": k_draft,
        "baseline_shared": True,
        "pass1_cuda_graph": pass1_graph,
        "gtp_cuda_graph": multipass_graph,
        "domino_cuda_graph": False,
        "domino_full_graph": False,
    }
    for name, expected in expected_summary.items():
        if summary.get(name) != expected:
            raise RuntimeError(
                f"{summary_path}: {name}={summary.get(name)!r} "
                f"!= {expected!r}"
            )

    response_taus = []
    accepted = rounds = exact_matches = 0
    for row in rows:
        expected_row = {
            "model": args.model,
            "family": "gt_preserve",
            "decode_mode": args.decode_mode,
            "num_draft_passes": num_passes,
            "pass1_cuda_graph": pass1_graph,
            "gtp_cuda_graph": multipass_graph,
            "baseline_shared": True,
            "block_size": block_size,
            "k_draft": k_draft,
        }
        for name, expected in expected_row.items():
            if row.get(name) != expected:
                raise RuntimeError(
                    f"{args.output}: row {name}={row.get(name)!r} "
                    f"!= {expected!r}"
                )
        lengths = [int(value) for value in row["acceptance_lengths"]]
        if not lengths or any(
            value < 1 or value > block_size for value in lengths
        ):
            raise RuntimeError(f"{args.output}: invalid acceptance lengths")
        if int(row["target_verifications"]) != len(lengths):
            raise RuntimeError(
                f"{args.output}: target verification count differs"
            )
        output_matches_baseline = (
            row["spec_output_sha256"] == row["baseline_output_sha256"]
        )
        if bool(row["output_matches_baseline"]) != output_matches_baseline:
            raise RuntimeError(
                f"{args.output}: baseline-match metadata is inconsistent"
            )
        exact_matches += int(output_matches_baseline)
        response_taus.append(statistics.mean(lengths))
        accepted += sum(value - 1 for value in lengths)
        rounds += len(lengths)

    tau = statistics.mean(response_taus)
    acceptance_rate = accepted / (k_draft * rounds)
    if not close(float(summary["tau"]), tau):
        raise RuntimeError(f"{summary_path}: tau does not match raw rows")
    if not close(float(summary["draft_acceptance_rate"]), acceptance_rate):
        raise RuntimeError(
            f"{summary_path}: draft acceptance does not match raw rows"
        )
    exact_match_rate = exact_matches / expected_responses
    if not close(float(summary["exact_match_rate"]), exact_match_rate):
        raise RuntimeError(
            f"{summary_path}: exact-match diagnostic does not match raw rows"
        )
    for name in ("spec_tok_s", "speedup", "ms_per_step"):
        value = float(summary[name])
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(f"{summary_path}: invalid {name}={value}")

    print(
        f"verified {args.suite} {args.decode_mode}: "
        f"{expected_responses} responses, tau={tau:.6f}, "
        f"acceptance={acceptance_rate:.4%}, "
        f"tok/s={summary['spec_tok_s']:.3f}, "
        f"target-baseline-exact={exact_match_rate:.2%}"
    )


if __name__ == "__main__":
    main()
