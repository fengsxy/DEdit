#!/usr/bin/env python3
"""Stage and upload the checkpoint set already present in the gpu1 handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi


@dataclass(frozen=True)
class Release:
    alias: str
    repo_name: str
    method: str
    target_model: str
    training_examples: int
    proposal_window: int
    recovery_level: str
    note: str = ""


RELEASES = (
    Release(
        "ablation_100k_proposal",
        "Qwen3-4B-DFlash-100K",
        "DFlash",
        "Qwen/Qwen3-4B",
        100_000,
        16,
        "weights_only",
        "Paper-facing matched 100K DFlash control.",
    ),
    Release(
        "ablation_100k_full",
        "Qwen3-4B-DEdit-100K-Ablation-Full",
        "DEdit",
        "Qwen/Qwen3-4B",
        100_000,
        16,
        "resume",
        "Full cell of the controlled 2x2 DEdit training-design ablation.",
    ),
    Release(
        "ablation_100k_minus_joint",
        "Qwen3-4B-DEdit-100K-Ablation-Minus-Joint",
        "DEdit",
        "Qwen/Qwen3-4B",
        100_000,
        16,
        "resume",
        "Controlled 2x2 ablation without joint proposal-and-edit training.",
    ),
    Release(
        "ablation_100k_minus_gt",
        "Qwen3-4B-DEdit-100K-Ablation-Minus-ProposalMix",
        "DEdit",
        "Qwen/Qwen3-4B",
        100_000,
        16,
        "resume",
        "Controlled 2x2 ablation without ProposalMix.",
    ),
    Release(
        "ablation_100k_minus_both",
        "Qwen3-4B-DEdit-100K-Ablation-Minus-Both",
        "DEdit",
        "Qwen/Qwen3-4B",
        100_000,
        16,
        "resume",
        "Controlled 2x2 ablation without joint training or ProposalMix.",
    ),
    Release(
        "topology_100k_bidirectional",
        "Qwen3-4B-DEdit-100K-Topology-Bidirectional",
        "DEdit",
        "Qwen/Qwen3-4B",
        100_000,
        16,
        "resume",
        "Trained topology control; not formally evaluated or paper-reportable.",
    ),
    Release(
        "topology_100k_causal",
        "Qwen3-4B-DEdit-100K-Topology-Causal",
        "DEdit",
        "Qwen/Qwen3-4B",
        100_000,
        16,
        "resume",
        "Trained topology control; not formally evaluated or paper-reportable.",
    ),
    Release(
        "fresh_editor_5l_seed42",
        "Qwen3-4B-DEdit-Fresh-Editor-5L-Seed42",
        "DEdit",
        "Qwen/Qwen3-4B",
        0,
        16,
        "weights_only",
        "Untrained editor initialization; this is not an experimental result.",
    ),
    Release(
        "dflash_4b",
        "Qwen3-4B-DFlash-800K",
        "DFlash",
        "Qwen/Qwen3-4B",
        800_000,
        16,
        "weights_only",
    ),
    Release(
        "domino_4b",
        "Qwen3-4B-Domino-800K",
        "Domino",
        "Qwen/Qwen3-4B",
        800_000,
        16,
        "weights_only",
    ),
    Release(
        "dspark_4b",
        "Qwen3-4B-DSpark-800K",
        "DSpark",
        "Qwen/Qwen3-4B",
        800_000,
        16,
        "weights_only",
        "Distributed optimizer shards are not present in the gpu1 handoff.",
    ),
    Release(
        "dedit_ce_w16_4b",
        "Qwen3-4B-DEdit-800K-W16",
        "DEdit",
        "Qwen/Qwen3-4B",
        800_000,
        16,
        "resume",
    ),
    Release(
        "dedit_ce_w32_4b",
        "Qwen3-4B-DEdit-800K-W32",
        "DEdit",
        "Qwen/Qwen3-4B",
        800_000,
        32,
        "resume",
        "Weights-only W16-to-W32 continuation, with its own fresh optimizer state.",
    ),
    Release(
        "dflash_8b",
        "Qwen3-8B-DFlash-800K",
        "DFlash",
        "Qwen/Qwen3-8B",
        800_000,
        16,
        "weights_only",
    ),
    Release(
        "domino_8b",
        "Qwen3-8B-Domino-800K",
        "Domino",
        "Qwen/Qwen3-8B",
        800_000,
        16,
        "weights_only",
    ),
    Release(
        "dspark_8b",
        "Qwen3-8B-DSpark-800K",
        "DSpark",
        "Qwen/Qwen3-8B",
        800_000,
        16,
        "weights_only",
        "Distributed optimizer shards are not present in the gpu1 handoff.",
    ),
    Release(
        "dedit_ce_w16_8b",
        "Qwen3-8B-DEdit-800K-W16",
        "DEdit",
        "Qwen/Qwen3-8B",
        800_000,
        16,
        "resume",
    ),
    Release(
        "dedit_ce_w32_8b",
        "Qwen3-8B-DEdit-800K-W32",
        "DEdit",
        "Qwen/Qwen3-8B",
        800_000,
        32,
        "resume",
        "Weights-only W16-to-W32 continuation, with its own fresh optimizer state.",
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inventory(root: Path) -> dict[str, dict]:
    payload = json.loads((root / "manifests/asset_inventory.json").read_text())
    return {item["id"]: item for item in payload["checkpoint_assets"]}


def stage_release(
    release: Release,
    handoff_root: Path,
    staging_root: Path,
    inventory: dict[str, dict],
    namespace: str,
) -> tuple[Path, dict]:
    source = (handoff_root / "checkpoints/flat" / release.alias).resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    stage = staging_root / release.repo_name
    stage.mkdir(parents=True, exist_ok=True)

    source_files = sorted(path for path in source.iterdir() if path.is_file())
    for source_file in source_files:
        destination = stage / source_file.name
        if destination.exists():
            if (
                destination.stat().st_size != source_file.stat().st_size
                or sha256(destination) != sha256(source_file)
            ):
                raise RuntimeError(f"staging drift: {destination}")
            continue
        try:
            os.link(source_file, destination)
        except OSError:
            shutil.copy2(source_file, destination)

    files = {}
    for path in source_files:
        staged = stage / path.name
        files[path.name] = {
            "bytes": staged.stat().st_size,
            "sha256": sha256(staged),
        }

    source_record = inventory[release.alias]
    manifest = {
        "schema_version": 1,
        "repo_id": f"{namespace}/{release.repo_name}",
        "method": release.method,
        "target_model": release.target_model,
        "training_examples": release.training_examples,
        "proposal_window": release.proposal_window,
        "recovery_level": release.recovery_level,
        "source_alias": release.alias,
        "source_lineage": source_record["source"],
        "source_lifecycle": source_record["lifecycle"],
        "note": release.note,
        "files": files,
    }
    (stage / "checkpoint_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    recovery = {
        "resume": (
            "resume-capable: the archived training state is included; use the "
            "matching frozen trainer and distributed topology"
        ),
        "weights_only": (
            "weights-only: evaluation and fresh-optimizer continuation are "
            "supported, but exact optimizer/scheduler resume is not"
        ),
    }[release.recovery_level]
    tags = "\n".join(
        [
            "- speculative-decoding",
            f"- {release.method.lower()}",
            "- qwen3",
        ]
    )
    readme = f"""---
base_model: {release.target_model}
library_name: transformers
tags:
{tags}
---

# {release.repo_name}

Private research checkpoint migrated from the sealed gpu1 DEdit handoff.

- Method: {release.method}
- Target model: {release.target_model}
- Training examples: {release.training_examples:,}
- Proposal window: W{release.proposal_window}
- Recovery level: {recovery}
- Source alias: `{release.alias}`
- Source lineage: `{source_record["source"]}`

{release.note}

See `checkpoint_manifest.json` for exact file sizes and SHA-256 hashes. Keep
this repository private until its release and licensing boundary is reviewed.
"""
    (stage / "README.md").write_text(readme)
    return stage, manifest


def remote_matches(api: HfApi, repo_id: str, stage: Path) -> bool:
    info = api.model_info(repo_id, files_metadata=True)
    if not info.private:
        raise RuntimeError(f"refusing to use public repo: {repo_id}")
    remote = {
        item.rfilename: item.size
        for item in info.siblings
        if item.rfilename
        and item.rfilename != ".gitattributes"
        and item.size is not None
    }
    local = {
        str(path.relative_to(stage)): path.stat().st_size
        for path in stage.iterdir()
        if path.is_file()
    }
    return local == remote


def write_status(path: Path, status: dict) -> None:
    path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--handoff-root", type=Path, default=Path("/home/ubuntu/DEdit"))
    parser.add_argument(
        "--staging-root",
        type=Path,
        default=Path("/home/ubuntu/DEdit-hf-staging"),
    )
    parser.add_argument("--namespace", default="liddlefish")
    parser.add_argument(
        "--hf-bin",
        default="/home/ubuntu/SpecForge/.venv/bin/hf",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--only", nargs="*", default=[])
    args = parser.parse_args()

    selected = [
        release
        for release in RELEASES
        if not args.only
        or release.alias in args.only
        or release.repo_name in args.only
    ]
    inventory = load_inventory(args.handoff_root)
    api = HfApi()
    status_path = args.staging_root / "upload_status.json"
    status = {
        "schema_version": 1,
        "namespace": args.namespace,
        "updated_unix": time.time(),
        "repos": {},
    }
    if status_path.exists():
        status = json.loads(status_path.read_text())

    for release in selected:
        repo_id = f"{args.namespace}/{release.repo_name}"
        print(f"=== {repo_id} ===", flush=True)
        stage, manifest = stage_release(
            release,
            args.handoff_root,
            args.staging_root,
            inventory,
            args.namespace,
        )
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        info = api.model_info(repo_id)
        if not info.private:
            raise RuntimeError(f"refusing to upload to public repo: {repo_id}")

        if remote_matches(api, repo_id, stage):
            print("already complete; skipping upload", flush=True)
        else:
            subprocess.run(
                [
                    args.hf_bin,
                    "upload-large-folder",
                    repo_id,
                    str(stage),
                    "--repo-type",
                    "model",
                    "--private",
                    "--num-workers",
                    str(args.num_workers),
                    "--no-bars",
                ],
                check=True,
            )
            if not remote_matches(api, repo_id, stage):
                raise RuntimeError(f"remote file inventory mismatch: {repo_id}")

        status["updated_unix"] = time.time()
        status["repos"][repo_id] = {
            "complete": True,
            "private": True,
            "recovery_level": release.recovery_level,
            "source_alias": release.alias,
            "files": manifest["files"],
        }
        write_status(status_path, status)
        print("verified complete and private", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
