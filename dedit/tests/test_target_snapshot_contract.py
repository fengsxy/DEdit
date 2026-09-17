"""Static checks for the public target-snapshot contract."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_target_registry_matches_dataset_lineage() -> None:
    targets = json.loads(
        (ROOT / "dedit/configs/targets.json").read_text(encoding="utf-8")
    )["targets"]
    datasets = json.loads(
        (ROOT / "dedit/data/datasets.json").read_text(encoding="utf-8")
    )["datasets"]
    assert set(targets) == {"qwen3-4b", "qwen3-8b"}
    for key, target in targets.items():
        assert target["model_id"] == datasets[key]["target_model_id"]
        assert target["revision"] == datasets[key]["target_revision"]
        assert re.fullmatch(r"[0-9a-f]{40}", target["revision"])
        assert re.fullmatch(r"[0-9a-f]{64}", target["config_sha256"])


def test_public_launcher_resolves_one_snapshot_for_all_target_consumers() -> None:
    launcher = (ROOT / "dedit/scripts/train_dedit.sh").read_text(encoding="utf-8")
    trainer = (ROOT / "scripts/train_dflash.py").read_text(encoding="utf-8")
    assert "--require-pinned-target-snapshot" in launcher
    assert '--target-model-path "$TARGET_SNAPSHOT"' in launcher
    assert "AutoTokenizer.from_pretrained(args.target_model_path)" in trainer
    assert "TargetEmbeddingsAndHead.from_pretrained(" in trainer
    assert "pretrained_model_name_or_path=args.target_model_path" in trainer


def test_paper_launcher_rejects_nonpaper_world_size(tmp_path: Path) -> None:
    environment = os.environ.copy()
    environment.update(
        {
            "TRAIN_DATA": str(tmp_path / "unused.jsonl"),
            "OUTPUT_DIR": str(tmp_path / "output"),
            "NNODES": "1",
            "NPROC_PER_NODE": "1",
        }
    )
    result = subprocess.run(
        ["bash", str(ROOT / "dedit/scripts/train_paper_qwen3_4b_w16.sh")],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "world size 1 != expected paper world size 16" in result.stderr
