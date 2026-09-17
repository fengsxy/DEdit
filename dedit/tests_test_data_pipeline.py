#!/usr/bin/env python3
"""Unit checks for the pinned public-data preparation pipeline."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dedit.scripts.prepare_training_data import (
    REGISTRY_PATH,
    load_registry,
    normalize_record,
    serialize_record,
)
from dedit.scripts.sample_jsonl import index_sha256, selected_indices


class DataPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = load_registry()

    def test_registry_has_both_target_scales(self):
        self.assertEqual(
            set(self.registry["datasets"]),
            {"qwen3-4b", "qwen3-8b"},
        )
        self.assertEqual(REGISTRY_PATH, ROOT / "dedit/data/datasets.json")

    def test_historical_sample_indices(self):
        for config in self.registry["datasets"].values():
            sample = config["paper_sample"]
            indices = selected_indices(
                config["expected_rows"],
                sample["rows"],
                sample["seed"],
            )
            self.assertEqual(
                index_sha256(indices),
                sample["selected_index_sha256"],
            )

    def test_canonical_serialization_variants(self):
        source = {
            "generator": "Qwen3-4B",
            "thinking": 0,
            "conversations": [
                {"content": "hé", "role": "user"},
                {"content": "ok", "role": "assistant"},
            ],
        }
        config = self.registry["datasets"]["qwen3-4b"]
        record = normalize_record(source, config)
        self.assertEqual(
            serialize_record(record, "default"),
            (
                '{"conversations": [{"role": "user", "content": "hé"}, '
                '{"role": "assistant", "content": "ok"}]}\n'
            ).encode(),
        )
        self.assertEqual(
            serialize_record(record, "compact"),
            (
                '{"conversations":[{"role":"user","content":"hé"},'
                '{"role":"assistant","content":"ok"}]}\n'
            ).encode(),
        )

    def test_null_content_uses_historical_string_coercion(self):
        source = {
            "generator": "Qwen3-8B",
            "thinking": 0,
            "conversations": [
                {"role": "user", "content": "Do not reply."},
                {"role": "assistant", "content": None},
            ],
        }
        config = self.registry["datasets"]["qwen3-8b"]
        record = normalize_record(source, config)
        self.assertEqual(record["conversations"][-1]["content"], "None")
        self.assertIn(b'"content":"None"', serialize_record(record, "compact"))

    def test_source_smoke_metadata(self):
        expected = {
            "qwen3-4b": (
                "3dadf1411c2d927965f871c7e62d3a1cd0289319591a1baa246d0d1555ce4918"
            ),
            "qwen3-8b": (
                "508768c87ba1ecdccef6b6abad30e8b54d812d55fe3e3110d87b3bbac0358cb8"
            ),
        }
        for key, digest in expected.items():
            smoke = self.registry["datasets"][key]["smoke_sample"]
            self.assertEqual(smoke["rows"], 16)
            self.assertEqual(smoke["selection"], "first_rows_in_source_order")
            self.assertEqual(smoke["sha256"], digest)

    def test_synthetic_smoke_data(self):
        path = ROOT / "dedit/data/smoke/synthetic_conversations.jsonl"
        records = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(records), 8)
        for record in records:
            self.assertEqual(list(record), ["conversations"])
            messages = record["conversations"]
            self.assertEqual(
                [message["role"] for message in messages],
                [
                    "user",
                    "assistant",
                ],
            )
            for message in messages:
                self.assertEqual(list(message), ["role", "content"])
                self.assertIsInstance(message["content"], str)


if __name__ == "__main__":
    unittest.main()
