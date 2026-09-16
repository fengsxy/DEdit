from __future__ import annotations

import sys
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if torch is not None:
    from visibility import build_edit_attention_mask  # noqa: E402


@unittest.skipIf(torch is None, "PyTorch is only available in the remote venv")
class VisibilityMaskTest(unittest.TestCase):
    def test_bidirectional_keeps_context_and_full_block(self) -> None:
        mask = build_edit_attention_mask(
            cached_context=3,
            fresh_context=2,
            block_size=4,
            device=torch.device("cpu"),
            mode="bidirectional",
        )
        self.assertEqual(tuple(mask.shape), (1, 1, 4, 9))
        self.assertTrue(bool(mask.all()))

    def test_causal_keeps_context_and_truncates_only_future_block(self) -> None:
        mask = build_edit_attention_mask(
            cached_context=3,
            fresh_context=2,
            block_size=4,
            device=torch.device("cpu"),
            mode="causal",
        )
        self.assertTrue(bool(mask[..., :5].all()))
        expected = torch.tril(torch.ones((4, 4), dtype=torch.bool))
        self.assertTrue(torch.equal(mask[0, 0, :, 5:], expected))

    def test_unknown_mode_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported"):
            build_edit_attention_mask(
                cached_context=0,
                fresh_context=1,
                block_size=4,
                device=torch.device("cpu"),
                mode="lookahead",
            )


if __name__ == "__main__":
    unittest.main()
