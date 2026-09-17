"""End-to-end tests for the frozen launcher-to-summarizer file contract."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SUITES = [
    "gsm8k",
    "math500",
    "aime25",
    "humaneval",
    "mbpp",
    "livecodebench",
    "mt-bench",
]
TARGET_REPOS = {
    "qwen3-4b": "liddlefish/Qwen3-4B-DEdit-800K-W32",
    "qwen3-8b": "liddlefish/Qwen3-8B-DEdit-800K-W32",
}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def write_cell(path: Path, passes: int) -> None:
    row = {
        "acceptance_lengths": [passes + 1, passes + 1],
        "k_draft": 31,
        "baseline_tpot_s": 0.04,
        "spec_tpot_s": 0.025 - passes * 0.002,
        "output_matches_baseline": True,
        "spec_output_sha256": "same-output",
        "baseline_output_sha256": "same-output",
        "spec_output_tokens": 8,
        "target_verifications": 2,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    write_json(
        path.with_suffix(".summary.json"),
        {
            "model": "ce_w32",
            "decode_mode": f"pass{passes}",
            "num_draft_passes": passes,
            "block_size": 32,
            "k_draft": 31,
            "pass1_cuda_graph": passes == 1,
            "gtp_cuda_graph": passes >= 2,
        },
    )


def materialize_full_launcher_outputs(output_root: Path) -> None:
    for suite in SUITES:
        suite_dir = output_root / "full" / suite
        suite_dir.mkdir(parents=True)
        (suite_dir / "baseline.jsonl").write_text(
            '{"kind":"baseline"}\n', encoding="utf-8"
        )
        for passes in (1, 2, 3, 4):
            for replicate in ("a", "b"):
                write_cell(
                    suite_dir / "ce_w32" / f"pass{passes}_{replicate}.jsonl",
                    passes,
                )
            write_json(
                suite_dir / "comparisons" / f"pass{passes}_b_vs_a.json",
                {"responses": 1, "input_matches": 1, "output_matches": 1},
            )
        for replicate in ("a", "b"):
            for reference, candidate in ((1, 2), (2, 3), (3, 4)):
                write_json(
                    suite_dir
                    / "comparisons"
                    / f"pass{candidate}_vs_pass{reference}_{replicate}.json",
                    {"responses": 1, "input_matches": 1, "output_matches": 1},
                )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("target", ["qwen3-4b", "qwen3-8b"])
def test_full_launcher_outputs_are_consumed_by_dispatcher(
    tmp_path: Path, target: str
) -> None:
    output_root = tmp_path / target
    materialize_full_launcher_outputs(output_root)

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "dedit/scripts/summarize_eval.py"),
            "--target",
            target,
            "--output-root",
            str(output_root),
            "--run-kind",
            "full",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    summary = json.loads((output_root / "summary.json").read_text(encoding="utf-8"))
    assert summary["protocol"]["checkpoint"] == TARGET_REPOS[target]
    assert summary["all_inputs_and_outputs_match"] is True

    manifest = output_root / "RESULTS.sha256"
    entries = manifest.read_text(encoding="utf-8").splitlines()
    assert entries
    for entry in entries:
        expected, relative = entry.split(maxsplit=1)
        assert not Path(relative).is_absolute()
        assert str(output_root) not in relative
        assert sha256_file(output_root / relative) == expected


@pytest.mark.parametrize("target", ["qwen3-4b", "qwen3-8b"])
def test_full_launcher_requires_screen_gate_and_emits_cross_pass_files(
    tmp_path: Path, target: str
) -> None:
    launcher_path = ROOT / "dedit/eval" / target / "run_suite.sh"
    launcher = launcher_path.read_text(encoding="utf-8")
    assert "RUN_KIND=full requires the passing seven-suite screen_summary.json" in (
        launcher
    )
    assert "pass${candidate}_vs_pass${reference}_${replicate}.json" in launcher

    environment = os.environ.copy()
    environment.pop("SCREEN_SUMMARY", None)
    environment.update(
        {
            "OUTPUT_ROOT": str(tmp_path / target),
            "RUN_KIND": "full",
            "SUITE": "gsm8k",
        }
    )
    result = subprocess.run(
        ["bash", str(launcher_path)],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "RUN_KIND=full requires" in result.stderr
