#!/usr/bin/env python3
"""Compare two result cells while preserving different proposal counts."""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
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


def row_tau(row: dict) -> float:
    return statistics.mean(int(value) for value in row["acceptance_lengths"])


def pooled_acceptance(rows: dict) -> float:
    accepted = sum(
        int(value) - 1
        for row in rows.values()
        for value in row["acceptance_lengths"]
    )
    proposed = sum(
        int(row["k_draft"]) * len(row["acceptance_lengths"])
        for row in rows.values()
    )
    return accepted / proposed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--require-output-match", action="store_true")
    parser.add_argument("--require-trajectory-match", action="store_true")
    args = parser.parse_args()

    reference = load_rows(args.reference)
    candidate = load_rows(args.candidate)
    if reference.keys() != candidate.keys():
        raise RuntimeError(f"{args.suite}: response-key multisets differ")

    input_matches = output_matches = trajectory_matches = 0
    wins = ties = losses = 0
    reference_taus = []
    candidate_taus = []
    for key in sorted(reference):
        left = reference[key]
        right = candidate[key]
        input_matches += (
            left["input_token_sha256"] == right["input_token_sha256"]
        )
        output_matches += (
            left["spec_output_sha256"] == right["spec_output_sha256"]
        )
        trajectory_matches += (
            left["acceptance_lengths"] == right["acceptance_lengths"]
        )
        left_tau = row_tau(left)
        right_tau = row_tau(right)
        reference_taus.append(left_tau)
        candidate_taus.append(right_tau)
        if math.isclose(left_tau, right_tau, rel_tol=0.0, abs_tol=1e-12):
            ties += 1
        elif right_tau > left_tau:
            wins += 1
        else:
            losses += 1

    responses = len(reference)
    if input_matches != responses:
        raise RuntimeError(f"{args.suite}: input hashes differ")
    if args.require_output_match and output_matches != responses:
        raise RuntimeError(
            f"{args.suite}: only {output_matches}/{responses} outputs match"
        )
    if args.require_trajectory_match and trajectory_matches != responses:
        raise RuntimeError(
            f"{args.suite}: only {trajectory_matches}/{responses} "
            "trajectories match"
        )

    left_tau = statistics.mean(reference_taus)
    right_tau = statistics.mean(candidate_taus)
    left_tok_s = 1.0 / statistics.mean(
        float(row["spec_tpot_s"]) for row in reference.values()
    )
    right_tok_s = 1.0 / statistics.mean(
        float(row["spec_tpot_s"]) for row in candidate.values()
    )
    result = {
        "suite": args.suite,
        "reference_model": next(iter(reference.values()))["model"],
        "candidate_model": next(iter(candidate.values()))["model"],
        "reference_mode": next(iter(reference.values()))["decode_mode"],
        "candidate_mode": next(iter(candidate.values()))["decode_mode"],
        "reference_k_draft": next(iter(reference.values()))["k_draft"],
        "candidate_k_draft": next(iter(candidate.values()))["k_draft"],
        "responses": responses,
        "input_matches": input_matches,
        "output_matches": output_matches,
        "trajectory_matches": trajectory_matches,
        "reference_tau": left_tau,
        "candidate_tau": right_tau,
        "delta_tau": right_tau - left_tau,
        "relative_tau": right_tau / left_tau - 1.0,
        "reference_accepted_drafts": left_tau - 1.0,
        "candidate_accepted_drafts": right_tau - 1.0,
        "reference_acceptance_rate": pooled_acceptance(reference),
        "candidate_acceptance_rate": pooled_acceptance(candidate),
        "reference_spec_tok_s": left_tok_s,
        "candidate_spec_tok_s": right_tok_s,
        "relative_spec_tok_s": right_tok_s / left_tok_s - 1.0,
        "candidate_vs_reference_wins_ties_losses": [wins, ties, losses],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
