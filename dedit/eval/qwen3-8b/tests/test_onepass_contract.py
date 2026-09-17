#!/usr/bin/env python3
"""Check the frozen evaluator exposes the intended P1 graph contract."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_onepass_contract() -> None:
    onepass = (ROOT / "gtp_graphed_onepass.py").read_text(encoding="utf-8")
    evaluator = (ROOT / "unified_eval.py").read_text(encoding="utf-8")
    assert "class GraphedOnePass" in onepass
    assert "graphed one-pass supports temperature=0 only" in onepass
    assert '"out": torch.zeros(1, self.block - 1' in onepass
    assert "from gtp_graphed_onepass import" in evaluator
    assert "--pass1-cuda-graph requires --decode-mode pass1" in evaluator
    assert '"draft_acceptance_rate": (' in evaluator
    print("Qwen3-8B direct-W32 P1 graph contract test passed")


if __name__ == "__main__":
    test_onepass_contract()
