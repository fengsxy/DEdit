from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from summarize_counterfactual import compact_round  # noqa: E402


def proposal(canonical: list[int], accepted: int) -> list[int]:
    values = canonical.copy()
    if accepted < len(values):
        values[accepted] = 999
    return values


class CompactRoundTest(unittest.TestCase):
    def test_fixed_p1_counterfactual_metrics(self) -> None:
        canonical = list(range(100, 116))
        p1 = proposal(canonical, 2)
        p1[4] = canonical[4]
        row = {
            "manifest_key": "general",
            "suite": "gsm8k",
            "manifest_position": 0,
            "original_index": 0,
            "turn_index": 0,
            "output_token_ids": [7] + canonical,
        }
        event = {
            "round_index": 0,
            "generated_offset": 0,
            "arms": {
                "dedit_p1_common16": {"proposal_ids": p1},
                "domino_causal_common16": {
                    "proposal_ids": proposal(canonical, 4)
                },
                "dedit_p2_common16": {
                    "proposal_ids": proposal(canonical, 6)
                },
                "dedit_p2_explicit_bidir_common16": {
                    "proposal_ids": proposal(canonical, 6)
                },
                "dedit_p2_causal_common16": {
                    "proposal_ids": proposal(canonical, 2)
                },
                "dedit_p3_common16": {
                    "proposal_ids": proposal(canonical, 7)
                },
                "dedit_p3_explicit_bidir_recursive_common16": {
                    "proposal_ids": proposal(canonical, 7)
                },
                "dedit_p3_causal_recursive_common16": {
                    "proposal_ids": proposal(canonical, 3)
                },
            },
        }

        result = compact_round(row, event, "general")

        self.assertEqual(result["accepted_a1"], 2)
        self.assertGreater(result["gap_g1"], 0)
        self.assertEqual(result["domino"], 4)
        self.assertEqual(result["delta_p2_bidir_minus_causal"], 4)
        self.assertEqual(result["delta_p3_bidir_minus_causal"], 4)
        self.assertTrue(result["p2_bidir_repairs_first_error"])
        self.assertFalse(result["p2_causal_repairs_first_error"])


if __name__ == "__main__":
    unittest.main()
