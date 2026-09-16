#!/usr/bin/env python3
"""Fail-closed checks for the source-only GitHub release."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MAX_GIT_FILE_BYTES = 95 * 1024 * 1024
FORBIDDEN_SUFFIXES = {
    ".bin",
    ".ckpt",
    ".nsys-rep",
    ".pt",
    ".pth",
    ".safetensors",
    ".sqlite",
}
FORBIDDEN_NAMES = {
    ".env",
    "token",
    "credentials",
    "training_state.pt",
}
SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
)


def tracked_files() -> list[Path]:
    output = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files"], text=True
    )
    return [ROOT / line for line in output.splitlines() if line]


def main() -> int:
    required = [
        ROOT / "scripts/train_dflash.py",
        ROOT / "specforge/core/dflash.py",
        ROOT / "dedit/scripts/train_dedit.sh",
        ROOT / "dedit/configs/qwen3-4b-dedit-w16.json",
        ROOT / "dedit/configs/qwen3-4b-dedit-w32.json",
        ROOT / "dedit/configs/qwen3-8b-dedit-w16.json",
        ROOT / "dedit/configs/qwen3-8b-dedit-w32.json",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"missing required release files: {missing}")

    for config in (ROOT / "dedit/configs").glob("*.json"):
        json.loads(config.read_text(encoding="utf-8"))

    problems: list[str] = []
    for path in tracked_files():
        stat = path.stat()
        relative = path.relative_to(ROOT)
        if stat.st_size > MAX_GIT_FILE_BYTES:
            problems.append(f"oversized file: {relative} ({stat.st_size} bytes)")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append(f"forbidden payload suffix: {relative}")
        if path.name.lower() in FORBIDDEN_NAMES:
            problems.append(f"forbidden credential/state filename: {relative}")
        if stat.st_size <= 4 * 1024 * 1024:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    problems.append(f"possible credential in {relative}")

    core = (ROOT / "specforge/core/dflash.py").read_text(encoding="utf-8")
    trainer = (ROOT / "scripts/train_dflash.py").read_text(encoding="utf-8")
    required_markers = {
        "ProposalMix pass-2 input": "oput_pass2_fill",
        "all-token pass-1 control": "oput_pass1_loss",
        "all-token pass-2 control": "oput_pass2_loss",
        "weights-only continuation": "--init-checkpoint",
        "bounded continuation": "--stop-after-step",
    }
    combined = core + "\n" + trainer
    for label, marker in required_markers.items():
        if marker not in combined:
            problems.append(f"missing method marker: {label} ({marker})")

    if problems:
        raise RuntimeError("\n".join(problems))
    print(f"release verification passed: {len(tracked_files())} tracked files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
