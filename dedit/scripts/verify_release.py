#!/usr/bin/env python3
"""Fail-closed checks for the source-only GitHub release."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
MAX_GIT_FILE_BYTES = 95 * 1024 * 1024
MAX_TEXT_SCAN_BYTES = 4 * 1024 * 1024
OFFICIAL_RUNNER_SHA256 = (
    "fe2c5161f4b02f941fb10c2b0323f267b84f9e90eb435679a81ed7da2291856a"
)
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
    "credentials",
    "token",
    "training_state.pt",
}
FORBIDDEN_BASENAMES = {
    "EXPERIMENT_RECORD.md",
    "LAUNCH_STATUS.md",
    "PUBLIC_USAGE.md",
}
FORBIDDEN_TRACKED_PATHS = {
    ".devcontainer/Dockerfile",
    ".devcontainer/devcontainer.json",
    ".github/workflows/publish_docs.yaml",
    ".github/workflows/publish_pypi.yaml",
    ".github/workflows/scripts/delete_gpu_process.sh",
    "tools/hf_upload_existing_checkpoints.py",
}
SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
)
MACHINE_PATTERNS = (
    ("FSx path", re.compile(r"/fsx/")),
    ("macOS user path", re.compile(r"/Users/")),
    ("cluster home path", re.compile(r"/home/ubuntu(?:/|$)")),
    ("gpu1 hostname", re.compile(r"\bgpu1\b")),
    ("HyperPod hostname", re.compile(r"\bhpd-agent[\w-]*\b")),
    ("scheduler job metadata", re.compile(r'"training_job_id"\s*:')),
)
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
EXPECTED_MODELS = {
    "qwen3_4b_dedit_w32": {
        "target_model": "Qwen/Qwen3-4B",
        "target_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "model_sha256": "de2f65a1a0f8547bc2426a9127bb01ff929f0d60d4594c690c1b9af169c21320",
    },
    "qwen3_8b_dedit_w32": {
        "target_model": "Qwen/Qwen3-8B",
        "target_revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "model_sha256": "607707c756a27ff31e30b98cde1530019f92071295df07ead556107cc71f9eac",
    },
}
HASH_MANIFESTS = {
    "dedit/eval/qwen3-4b/SOURCE_MANIFEST.sha256": "dedit/eval/qwen3-4b",
    "dedit/eval/qwen3-8b/SOURCE_MANIFEST.sha256": "dedit/eval/qwen3-8b",
    "dedit/repro/future_visibility/SOURCE_MANIFEST.sha256": "dedit/repro/future_visibility",
    "dedit/repro/training_ablation/train/SOURCE_MANIFEST.sha256": "dedit/repro/training_ablation/train",
    "dedit/repro/training_ablation/eval/SOURCE_MANIFEST.sha256": "dedit/repro/training_ablation/eval",
    "dedit/artifacts/SHA256SUMS": ".",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracked_files() -> list[Path]:
    output = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True)
    return [ROOT / line for line in output.splitlines() if line]


def verify_hash_manifest(manifest_path: Path, base: Path, problems: list[str]) -> None:
    seen: set[str] = set()
    for line_number, line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            expected, relative = line.split(maxsplit=1)
        except ValueError:
            problems.append(
                f"invalid hash manifest line: "
                f"{manifest_path.relative_to(ROOT)}:{line_number}"
            )
            continue
        relative = relative.removeprefix("*")
        if relative in seen:
            problems.append(
                f"duplicate hash entry: "
                f"{manifest_path.relative_to(ROOT)} -> {relative}"
            )
            continue
        seen.add(relative)
        source = (base / relative).resolve()
        try:
            source.relative_to(ROOT)
        except ValueError:
            problems.append(
                f"hash entry escapes repository: "
                f"{manifest_path.relative_to(ROOT)} -> {relative}"
            )
            continue
        if not source.is_file():
            problems.append(
                f"missing hash target: "
                f"{manifest_path.relative_to(ROOT)} -> {relative}"
            )
            continue
        actual = sha256_file(source)
        if actual != expected:
            problems.append(
                f"hash drift: {manifest_path.relative_to(ROOT)} -> {relative}"
            )


def verify_markdown_links(paths: list[Path], problems: list[str]) -> None:
    for path in paths:
        if path.suffix.lower() != ".md":
            continue
        text = path.read_text(encoding="utf-8")
        for raw_target in MARKDOWN_LINK.findall(text):
            target = raw_target.strip()
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]
            else:
                target = target.split(maxsplit=1)[0]
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or target.startswith("#"):
                continue
            relative = unquote(parsed.path)
            if not relative:
                continue
            destination = (path.parent / relative).resolve()
            try:
                destination.relative_to(ROOT)
            except ValueError:
                problems.append(
                    f"Markdown link escapes repository: "
                    f"{path.relative_to(ROOT)} -> {target}"
                )
                continue
            if not destination.exists():
                problems.append(
                    f"broken Markdown link: " f"{path.relative_to(ROOT)} -> {target}"
                )


def verify_model_registry(problems: list[str]) -> None:
    registry_path = ROOT / "dedit/configs/models.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if set(registry) != set(EXPECTED_MODELS):
        problems.append("portable model registry keys drifted")
        return
    hashes: list[str] = []
    for key, expected in EXPECTED_MODELS.items():
        observed = registry[key]
        for field, value in expected.items():
            if observed.get(field) != value:
                problems.append(f"{key}: {field} drifted")
        hashes.append(observed.get("model_sha256", ""))
    if len(set(hashes)) != len(hashes):
        problems.append("4B and 8B checkpoint hashes must be distinct")

    target_registries = {
        "qwen3_4b_dedit_w32": ROOT / "dedit/eval/qwen3-4b/models.json",
        "qwen3_8b_dedit_w32": ROOT / "dedit/eval/qwen3-8b/models.json",
    }
    for key, path in target_registries.items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if list(payload) != ["ce_w32"]:
            problems.append(f"{path.relative_to(ROOT)}: registry keys drifted")
            continue
        if payload["ce_w32"].get("model_sha256") != (
            EXPECTED_MODELS[key]["model_sha256"]
        ):
            problems.append(f"{path.relative_to(ROOT)}: model hash drifted")


def verify_eval_manifests(problems: list[str]) -> None:
    targets = {
        "qwen3-4b": EXPECTED_MODELS["qwen3_4b_dedit_w32"],
        "qwen3-8b": EXPECTED_MODELS["qwen3_8b_dedit_w32"],
    }
    expected_pin = {
        "commit": "94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756",
        "benchmark_sha256": "12100b7084d2e0b50be3d9c36092361310445fb8daed951e494863489fbd6bdf",
        "model_sha256": "6dfb12d0eeebe085d78d23fc816a481a8b25257fd76891e939a41423c29c697b",
    }
    for directory, expected in targets.items():
        for name in ("screen.json", "full.json"):
            path = ROOT / "dedit/eval" / directory / "manifests" / name
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("target_model") != expected["target_model"]:
                problems.append(f"{path.relative_to(ROOT)}: target drifted")
            if payload.get("target_revision") != expected["target_revision"]:
                problems.append(f"{path.relative_to(ROOT)}: revision drifted")
            if payload.get("pin") != expected_pin:
                problems.append(f"{path.relative_to(ROOT)}: source pin drifted")


def main() -> int:
    required = [
        ROOT / "README.md",
        ROOT / "agent_readme.md",
        ROOT / "docs/INSTALL.md",
        ROOT / "docs/ARTIFACT_MAP.md",
        ROOT / "docs/REPRODUCIBILITY.md",
        ROOT / "scripts/train_dflash.py",
        ROOT / "specforge/core/dflash.py",
        ROOT / "dedit/checkpoints/README.md",
        ROOT / "dedit/scripts/train_dedit.sh",
        ROOT / "dedit/scripts/official_aligned_eval.py",
        ROOT / "dedit/scripts/setup_eval_dependencies.sh",
        ROOT / "dedit/configs/qwen3-4b-dedit-w16.json",
        ROOT / "dedit/configs/qwen3-4b-dedit-w32.json",
        ROOT / "dedit/configs/qwen3-8b-dedit-w16.json",
        ROOT / "dedit/configs/qwen3-8b-dedit-w32.json",
        ROOT / "dedit/eval/qwen3-4b/manifests/screen.json",
        ROOT / "dedit/eval/qwen3-4b/manifests/full.json",
        ROOT / "dedit/eval/qwen3-8b/manifests/screen.json",
        ROOT / "dedit/eval/qwen3-8b/manifests/full.json",
        ROOT / "dedit/artifacts/SHA256SUMS",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"missing required release files: {missing}")

    paths = tracked_files()
    relative_paths = {str(path.relative_to(ROOT)) for path in paths}
    problems: list[str] = []
    for forbidden in sorted(FORBIDDEN_TRACKED_PATHS & relative_paths):
        problems.append(f"forbidden internal release file: {forbidden}")

    for path in paths:
        if not path.is_file():
            problems.append(f"tracked path is not a file: {path.relative_to(ROOT)}")
            continue
        stat = path.stat()
        relative = path.relative_to(ROOT)
        if stat.st_size > MAX_GIT_FILE_BYTES:
            problems.append(f"oversized file: {relative} ({stat.st_size} bytes)")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append(f"forbidden payload suffix: {relative}")
        if path.name.lower() in FORBIDDEN_NAMES:
            problems.append(f"forbidden credential/state filename: {relative}")
        if path.name in FORBIDDEN_BASENAMES:
            problems.append(f"forbidden internal Markdown: {relative}")
        if path.suffix.lower() == ".json":
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                problems.append(f"invalid JSON: {relative}: {error}")
        if stat.st_size <= MAX_TEXT_SCAN_BYTES:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    problems.append(f"possible credential in {relative}")
            if relative != Path("dedit/scripts/verify_release.py"):
                for label, pattern in MACHINE_PATTERNS:
                    if pattern.search(text):
                        problems.append(f"{label} in {relative}")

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
    if sha256_file(ROOT / "dedit/scripts/official_aligned_eval.py") != (
        OFFICIAL_RUNNER_SHA256
    ):
        problems.append("official aligned evaluator hash drifted")

    verify_model_registry(problems)
    verify_eval_manifests(problems)
    verify_markdown_links(paths, problems)
    for manifest, base in HASH_MANIFESTS.items():
        verify_hash_manifest(ROOT / manifest, ROOT / base, problems)

    if problems:
        raise RuntimeError("\n".join(problems))
    print(f"release verification passed: {len(paths)} tracked files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
