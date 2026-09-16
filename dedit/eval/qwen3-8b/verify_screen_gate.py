#!/usr/bin/env python3
"""Release full jobs only after the seven-suite P1-P4 screen validates."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


SUITES = {
    "gsm8k",
    "math500",
    "aime25",
    "humaneval",
    "mbpp",
    "livecodebench",
    "mt-bench",
}
MODES = ["pass1", "pass2", "pass3", "pass4"]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_screen_gate.py SCREEN_SUMMARY.json")
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    protocol = data["protocol"]
    if data.get("status") != "screened":
        raise RuntimeError("screen summary status drifted")
    if protocol["run_kind"] != "screen":
        raise RuntimeError("not a screen summary")
    if set(protocol["suites"]) != SUITES:
        raise RuntimeError("screen suite set is incomplete")
    if protocol["decode_modes"] != MODES:
        raise RuntimeError("screen decode modes drifted")
    if not data["all_inputs_and_outputs_match"]:
        raise RuntimeError("P1-P4 screen input/output parity failed")
    for mode in MODES:
        for metric in (
            "tau",
            "draft_acceptance_rate",
            "spec_tok_s",
            "speedup",
        ):
            value = float(data["macro"][mode][metric])
            if not math.isfinite(value) or value <= 0:
                raise RuntimeError(f"{mode}: invalid {metric}")
    print("seven-suite Qwen3-8B CE W32 P1-P4 screen gate passed")


if __name__ == "__main__":
    main()
