#!/usr/bin/env python3
"""Dispatch the frozen seven-suite summarizer for one target scale."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET_SUMMARIZERS = {
    "qwen3-4b": ROOT / "dedit/eval/qwen3-4b/summarize.py",
    "qwen3-8b": ROOT / "dedit/eval/qwen3-8b/summarize.py",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=sorted(TARGET_SUMMARIZERS), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-kind", choices=["screen", "full"], required=True)
    args = parser.parse_args()

    subprocess.run(
        [
            sys.executable,
            str(TARGET_SUMMARIZERS[args.target]),
            "--output-root",
            str(args.output_root),
            "--run-kind",
            args.run_kind,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
