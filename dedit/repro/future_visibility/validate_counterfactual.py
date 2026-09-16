#!/usr/bin/env python3
"""Validate one restartable DEdit future-visibility counterfactual."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from trace_utils import (
    atomic_write_json,
    load_jsonl_and_repair_tail,
    sha256_file,
    token_sha256,
)


COMMON_ARMS = (
    "dedit_p1_common16",
    "domino_causal_common16",
    "dedit_p2_common16",
    "dedit_p2_explicit_bidir_common16",
    "dedit_p2_causal_common16",
    "dedit_p3_common16",
    "dedit_p3_explicit_bidir_recursive_common16",
    "dedit_p3_causal_recursive_common16",
)
INTERMEDIATE_PASSES = (
    "dedit_p1_full31",
    "dedit_p2_full31",
    "dedit_p2_explicit_bidir_full31",
    "dedit_p2_causal_full31",
    "dedit_p3_full31",
    "dedit_p3_explicit_bidir_recursive_full31",
    "dedit_p3_causal_recursive_full31",
)
PROFILE_FIELDS = (
    "selected_probability",
    "top1_probability",
    "top1_top2_margin",
)


def accepted(proposal: list[int], target: list[int]) -> int:
    count = 0
    for proposal_id, target_id in zip(proposal, target):
        if int(proposal_id) != int(target_id):
            break
        count += 1
    return count


def validate_profile(
    payload: dict[str, Any],
    length: int,
    label: str,
) -> list[str]:
    errors = []
    for field in PROFILE_FIELDS:
        values = payload.get(field)
        if not isinstance(values, list) or len(values) != length:
            errors.append(f"{label}: {field} length mismatch")
    return errors


def validate_record(
    row: dict[str, Any],
    identity_sha256: str,
    require_reference_match: bool,
) -> list[str]:
    errors: list[str] = []
    key = row.get("record_key", "<missing>")
    if row.get("identity_sha256") != identity_sha256:
        errors.append(f"{key}: identity mismatch")
    if row.get("complete") is not True:
        errors.append(f"{key}: record is incomplete")
    output_ids = row.get("output_token_ids", [])
    if token_sha256(output_ids) != row.get("output_sha256"):
        errors.append(f"{key}: output token hash mismatch")
    if require_reference_match and row.get("output_matches_reference") is not True:
        errors.append(f"{key}: output does not match direct reference")

    events = row.get("events", [])
    lengths = row.get("trajectory_acceptance_lengths", [])
    if len(events) != row.get("steps") or len(events) != len(lengths):
        errors.append(f"{key}: event/step/acceptance counts differ")
        return errors

    expected_offset = 0
    reconstructed: list[int] = []
    for event_index, event in enumerate(events):
        label = f"{key}:event-{event_index}"
        if int(event.get("round_index", -1)) != event_index:
            errors.append(f"{label}: non-contiguous round index")
        if int(event.get("generated_offset", -1)) != expected_offset:
            errors.append(
                f"{label}: generated offset "
                f"{event.get('generated_offset')} != {expected_offset}"
            )
        if event.get("trajectory") != row.get("trajectory"):
            errors.append(f"{label}: trajectory drift")

        arms = event.get("arms", {})
        if set(arms) != set(COMMON_ARMS):
            errors.append(f"{label}: common arm set drift")
            continue
        for arm_name in COMMON_ARMS:
            arm = arms[arm_name]
            proposal = arm.get("proposal_ids", [])
            posterior = arm.get("target_posterior_ids", [])
            if len(proposal) != 16 or len(posterior) != 16:
                errors.append(f"{label}:{arm_name}: expected 16 tokens")
                continue
            expected_accepted = accepted(proposal, posterior)
            if int(arm.get("accepted_proposals", -1)) != expected_accepted:
                errors.append(f"{label}:{arm_name}: accepted count drift")
            if int(arm.get("natural_tau", -1)) != expected_accepted + 1:
                errors.append(f"{label}:{arm_name}: tau drift")
            errors.extend(
                validate_profile(arm, 16, f"{label}:{arm_name}")
            )

        intermediate = event.get("intermediate", {})
        if set(intermediate) != set(INTERMEDIATE_PASSES):
            errors.append(f"{label}: intermediate pass set drift")
            continue
        for pass_name in INTERMEDIATE_PASSES:
            payload = intermediate[pass_name]
            proposal = payload.get("proposal_ids", [])
            if len(proposal) != 31:
                errors.append(f"{label}:{pass_name}: expected 31 tokens")
            errors.extend(
                validate_profile(payload, 31, f"{label}:{pass_name}")
            )
        if (
            arms["dedit_p1_common16"]["proposal_ids"]
            != intermediate["dedit_p1_full31"]["proposal_ids"][:16]
        ):
            errors.append(f"{label}: P1 common prefix drift")
        if (
            arms["dedit_p2_common16"]["proposal_ids"]
            != intermediate["dedit_p2_full31"]["proposal_ids"][:16]
        ):
            errors.append(f"{label}: P2 common prefix drift")
        if (
            arms["dedit_p2_explicit_bidir_common16"]["proposal_ids"]
            != intermediate[
                "dedit_p2_explicit_bidir_full31"
            ]["proposal_ids"][:16]
        ):
            errors.append(f"{label}: explicit-bidir P2 prefix drift")
        if (
            arms["dedit_p2_causal_common16"]["proposal_ids"]
            != intermediate["dedit_p2_causal_full31"]["proposal_ids"][:16]
        ):
            errors.append(f"{label}: causal P2 common prefix drift")
        if (
            arms["dedit_p3_common16"]["proposal_ids"]
            != intermediate["dedit_p3_full31"]["proposal_ids"][:16]
        ):
            errors.append(f"{label}: P3 common prefix drift")
        if (
            arms[
                "dedit_p3_explicit_bidir_recursive_common16"
            ]["proposal_ids"]
            != intermediate[
                "dedit_p3_explicit_bidir_recursive_full31"
            ]["proposal_ids"][:16]
        ):
            errors.append(f"{label}: explicit-bidir P3 prefix drift")
        if (
            arms["dedit_p3_causal_recursive_common16"]["proposal_ids"]
            != intermediate[
                "dedit_p3_causal_recursive_full31"
            ]["proposal_ids"][:16]
        ):
            errors.append(f"{label}: recursive causal P3 prefix drift")

        trajectory_posterior = event.get(
            "trajectory_target_posterior_ids", []
        )
        p3_full = intermediate["dedit_p3_full31"]["proposal_ids"]
        if len(trajectory_posterior) != 31:
            errors.append(f"{label}: expected 31 trajectory targets")
            trajectory_accepted = -1
        else:
            trajectory_accepted = accepted(p3_full, trajectory_posterior)
            if int(event.get("trajectory_accepted_proposals", -1)) != (
                trajectory_accepted
            ):
                errors.append(f"{label}: trajectory accepted count drift")
        if int(lengths[event_index]) != trajectory_accepted + 1:
            errors.append(f"{label}: trajectory tau drift")
        expected_common_p3 = min(max(trajectory_accepted, 0), 16)
        if int(
            arms["dedit_p3_common16"].get("accepted_proposals", -1)
        ) != expected_common_p3:
            errors.append(f"{label}: P3 common accepted count drift")

        protocol = event.get("protocol", {})
        if protocol.get("shared_state_source") != "dedit_w32_p1":
            errors.append(f"{label}: shared-state source drift")
        if int(protocol.get("common_proposals", -1)) != 16:
            errors.append(f"{label}: common proposal count drift")
        if int(protocol.get("dedit_right_context_proposals", -1)) != 31:
            errors.append(f"{label}: DEdit right-context count drift")
        if protocol.get("counterfactual_p1_fixed") is not True:
            errors.append(f"{label}: counterfactual P1 is not fixed")
        if protocol.get("counterfactual_recursive_passes") != [2, 3]:
            errors.append(f"{label}: causal edit pass set drift")
        if protocol.get("primary_contrast") != (
            "explicit_all_visible_mask_vs_explicit_causal_mask"
        ):
            errors.append(f"{label}: primary contrast drift")

        mask_control = event.get("mask_control")
        diagnostic_fields = (
            "p2_native_vs_explicit_bidir_max_abs_logit_delta",
            "p3_native_vs_explicit_bidir_max_abs_logit_delta",
        )
        if not isinstance(mask_control, dict):
            errors.append(f"{label}: mask control is missing")
        else:
            for field in diagnostic_fields:
                value = mask_control.get(field)
                if (
                    not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or float(value) < 0
                ):
                    errors.append(
                        f"{label}: invalid mask diagnostic {field}"
                    )

        emission = event.get("trajectory_emission", {})
        emitted_ids = [int(value) for value in emission.get("emitted_ids", [])]
        if len(emitted_ids) != int(emission.get("emitted", -1)):
            errors.append(f"{label}: emitted token count mismatch")
        reconstructed.extend(emitted_ids)
        terminal_bonus = bool(
            emission.get("terminal_bonus_emitted", False)
        )
        if terminal_bonus:
            terminal_id = emission.get("terminal_bonus_id")
            if terminal_id is None:
                errors.append(f"{label}: terminal bonus token missing")
            else:
                reconstructed.append(int(terminal_id))
            if event_index + 1 != len(events):
                errors.append(f"{label}: terminal bonus is not final")
        expected_offset += len(emitted_ids) + int(terminal_bonus)

    if reconstructed != output_ids:
        errors.append(f"{key}: round emissions do not reconstruct output")
    if expected_offset != int(row.get("output_tokens", -1)):
        errors.append(f"{key}: output token count mismatch")
    return errors


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    events = [event for row in rows for event in row["events"]]
    mask_controls = [event["mask_control"] for event in events]
    p2_deltas = [
        int(
            event["arms"]["dedit_p2_explicit_bidir_common16"][
                "accepted_proposals"
            ]
        )
        - int(
            event["arms"]["dedit_p2_causal_common16"][
                "accepted_proposals"
            ]
        )
        for event in events
    ]
    p3_deltas = [
        int(
            event["arms"][
                "dedit_p3_explicit_bidir_recursive_common16"
            ]["accepted_proposals"]
        )
        - int(
            event["arms"]["dedit_p3_causal_recursive_common16"][
                "accepted_proposals"
            ]
        )
        for event in events
    ]
    wins = Counter(
        "bidirectional"
        if delta > 0
        else "causal"
        if delta < 0
        else "tie"
        for delta in p3_deltas
    )
    return {
        "records": len(rows),
        "rounds": len(events),
        "official_style_tau": statistics.mean(
            float(row["trajectory_natural_tau"]) for row in rows
        ),
        "round_weighted_tau": statistics.mean(
            int(value)
            for row in rows
            for value in row["trajectory_acceptance_lengths"]
        ),
        "common_mean_accepted": {
            arm: statistics.mean(
                int(event["arms"][arm]["accepted_proposals"])
                for event in events
            )
            for arm in COMMON_ARMS
        },
        "p2_explicit_bidir_minus_causal_round_mean": statistics.mean(
            p2_deltas
        ),
        "p3_explicit_bidir_minus_recursive_causal_round_mean": statistics.mean(
            p3_deltas
        ),
        "p3_winner_counts": dict(sorted(wins.items())),
        "reference_match_counts": dict(
            sorted(
                Counter(str(row.get("output_matches_reference")) for row in rows).items()
            )
        ),
        "native_vs_explicit_bidir_mask_path": {
            "p2_top1_drift_rounds": sum(
                not item[
                    "p2_native_vs_explicit_bidir_top1_equal"
                ]
                for item in mask_controls
            ),
            "p3_top1_drift_rounds": sum(
                not item[
                    "p3_native_vs_explicit_bidir_top1_equal"
                ]
                for item in mask_controls
            ),
            "p2_max_abs_logit_delta": max(
                float(
                    item[
                        "p2_native_vs_explicit_bidir_max_abs_logit_delta"
                    ]
                )
                for item in mask_controls
            ),
            "p3_max_abs_logit_delta": max(
                float(
                    item[
                        "p3_native_vs_explicit_bidir_max_abs_logit_delta"
                    ]
                )
                for item in mask_controls
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--require-reference-match", action="store_true")
    args = parser.parse_args()

    meta_path = args.output_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("complete") is not True:
        raise RuntimeError(f"{meta_path}: run is not marked complete")
    identity_sha256 = meta["identity_sha256"]

    rows = []
    shard_hashes = {}
    errors = []
    for shard in sorted((args.output_dir / "shards").glob("rank-*.jsonl")):
        shard_rows, repaired = load_jsonl_and_repair_tail(shard)
        if repaired:
            errors.append(f"{shard}: incomplete tail required repair")
        rows.extend(shard_rows)
        shard_hashes[str(shard.relative_to(args.output_dir))] = sha256_file(
            shard
        )
    keys = [row.get("record_key") for row in rows]
    if len(keys) != len(set(keys)):
        errors.append("duplicate record keys")
    if len(rows) != int(meta["expected_records"]):
        errors.append(
            f"record count {len(rows)} != {meta['expected_records']}"
        )
    for row in rows:
        errors.extend(
            validate_record(
                row,
                identity_sha256,
                args.require_reference_match,
            )
        )
    if errors:
        preview = "\n".join(errors[:50])
        raise RuntimeError(
            f"trace validation failed with {len(errors)} errors:\n{preview}"
        )

    payload = {
        "complete": True,
        "identity_sha256": identity_sha256,
        "meta_sha256": sha256_file(meta_path),
        "shard_sha256": shard_hashes,
        "summary": summarize(rows),
    }
    atomic_write_json(args.output_dir / "validation.json", payload)
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
