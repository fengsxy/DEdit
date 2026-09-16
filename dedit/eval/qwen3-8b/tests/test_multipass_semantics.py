#!/usr/bin/env python3
"""CPU unit tests for recursive token-canvas refinement."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gtp_graphed_multipass import GraphedMultiPass  # noqa: E402


class FakeModel:
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.canvases = []

    def __call__(self, *, noise_embedding, **_kwargs):
        ids = noise_embedding.argmax(dim=-1)
        self.canvases.append(ids.clone())
        return F.one_hot(
            (ids + 1) % self.vocab_size,
            num_classes=self.vocab_size,
        ).float()


def test_each_pass_consumes_previous_argmax() -> None:
    vocab_size = 6
    model = FakeModel(vocab_size)
    graphed = object.__new__(GraphedMultiPass)
    graphed.model = model
    graphed.cache = object()
    graphed.embed = lambda ids: F.one_hot(
        ids, num_classes=vocab_size
    ).float()
    graphed.head = lambda hidden: hidden
    graphed.block = 4
    graphed.num_passes = 4
    graphed.mask = None

    buffers = {
        "th": torch.zeros(1, 1, 1),
        "blk": torch.tensor([[5, 0, 0, 0]]),
        "pos": torch.arange(5).unsqueeze(0),
        "cpos": torch.arange(5),
        "out": torch.zeros(1, 3, dtype=torch.long),
    }
    graphed._body(buffers)

    assert len(model.canvases) == 4
    assert [canvas[0, 1:].tolist() for canvas in model.canvases] == [
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [3, 3, 3],
    ]
    assert buffers["out"].tolist() == [[4, 4, 4]]


if __name__ == "__main__":
    test_each_pass_consumes_previous_argmax()
    print("multipass semantics tests passed")
