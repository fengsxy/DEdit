#!/usr/bin/env python3
"""Derive the one-prompt smoke manifest from the pinned full manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "manifests" / "full.json"
DESTINATION = HERE / "manifests" / "smoke.json"


def main() -> None:
    manifest = json.loads(SOURCE.read_text(encoding="utf-8"))
    suite = manifest["suites"]["gsm8k"]
    prompt = suite["prompts"][0]
    suite["prompts"] = [prompt]
    suite["num_selected"] = 1
    suite["prompt_set_sha256"] = hashlib.sha256(
        prompt["turns_sha256"].encode("ascii")
    ).hexdigest()
    manifest["suites"] = {"gsm8k": suite}
    manifest["max_samples"] = 1
    manifest["selection"] = (
        "first full-manifest GSM8K prompt; smoke only"
    )
    DESTINATION.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(DESTINATION)


if __name__ == "__main__":
    main()
