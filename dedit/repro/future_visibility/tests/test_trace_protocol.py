#!/usr/bin/env python3

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trace_utils import (  # noqa: E402
    append_jsonl_durable,
    compare_token_sequences,
    load_baseline_rows,
    load_jsonl_and_repair_tail,
    select_aligned_baseline,
)
from validate_counterfactual import accepted  # noqa: E402


class AcceptanceTest(unittest.TestCase):
    def test_contiguous_prefix_only(self) -> None:
        self.assertEqual(
            accepted([10, 11, 99, 13], [10, 11, 12, 13]),
            2,
        )

    def test_full_prefix(self) -> None:
        self.assertEqual(accepted([1, 2, 3], [1, 2, 3]), 3)


class ComparisonTest(unittest.TestCase):
    def test_repair_without_prefix_corruption(self) -> None:
        result = compare_token_sequences(
            source_ids=[10, 11, 12, 13],
            output_ids=[10, 11, 22, 13],
            target_ids=[10, 11, 22, 99],
            source_accepted=2,
            output_accepted=3,
        )
        self.assertEqual(result["changed_positions"], [2])
        self.assertTrue(result["first_rejection_repaired"])
        self.assertFalse(result["accepted_prefix_corrupted"])
        self.assertEqual(result["accepted_delta"], 1)


class JsonlRepairTest(unittest.TestCase):
    def test_repairs_only_incomplete_tail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rank-00000.jsonl"
            append_jsonl_durable(path, {"key": "one"})
            with path.open("ab") as handle:
                handle.write(b'{"key":"partial"')

            rows, repaired = load_jsonl_and_repair_tail(path)
            self.assertTrue(repaired)
            self.assertEqual(rows, [{"key": "one"}])
            self.assertEqual(
                [json.loads(line) for line in path.read_text().splitlines()],
                [{"key": "one"}],
            )


class BaselineLookupTest(unittest.TestCase):
    def baseline_row(
        self,
        *,
        original_index=0,
        turn_index=0,
        input_hash="mismatch",
        output_text="answer",
    ):
        return {
            "original_index": original_index,
            "turn_index": turn_index,
            "input_token_sha256": input_hash,
            "baseline_output_tokens": 1,
            "baseline_output_sha256": "output-hash",
            "baseline_output_text": output_text,
        }

    def test_identical_duplicate_baseline_row_is_deduplicated(self) -> None:
        row = self.baseline_row()
        repeated = {
            **row,
            "baseline_ttft_s": 9.0,
            "baseline_tpot_s": 8.0,
        }
        row["baseline_ttft_s"] = 1.0
        row["baseline_tpot_s"] = 2.0
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "baseline.jsonl"
            path.write_text(
                json.dumps(row) + "\n" + json.dumps(repeated) + "\n",
                encoding="utf-8",
            )
            rows, digest = load_baseline_rows(path)

        self.assertEqual(len(rows), 1)
        self.assertIsNotNone(digest)

    def test_single_turn_ignores_input_mismatched_baseline(self) -> None:
        baseline, matched = select_aligned_baseline(
            {(0, 0): self.baseline_row()},
            (0, 0),
            "current-input",
            required=False,
        )

        self.assertFalse(matched)
        self.assertIsNone(baseline)

    def test_multi_turn_requires_input_matched_baseline(self) -> None:
        with self.assertRaisesRegex(
            RuntimeError,
            "input-matched frozen baseline",
        ):
            select_aligned_baseline(
                {(0, 0): self.baseline_row()},
                (0, 0),
                "current-input",
                required=True,
            )

    def test_matching_baseline_is_retained(self) -> None:
        baseline, matched = select_aligned_baseline(
            {
                (0, 0): self.baseline_row(
                    input_hash="current-input"
                )
            },
            (0, 0),
            "current-input",
            required=False,
        )

        self.assertTrue(matched)
        self.assertEqual(baseline["baseline_output_sha256"], "output-hash")


if __name__ == "__main__":
    unittest.main()
