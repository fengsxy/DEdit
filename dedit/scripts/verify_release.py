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
EXPECTED_DATASETS = {
    "qwen3-4b": {
        "hf_repo_id": "memset0/nemotron-mixed-800k-qwen3-4b-nothink",
        "hf_revision": "df5f236bf69ce3c5bcd7eef54f246e403a49800d",
        "expected_rows": 799864,
        "target_model_id": "Qwen/Qwen3-4B",
        "target_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "canonical_sha256": (
            "d76daf3c8a9734ed7ea47aa0b84f809a4356ed3232a77b83ce2b0d2088b3ff77"
        ),
        "json_separators": "default",
        "smoke_sha256": (
            "3dadf1411c2d927965f871c7e62d3a1cd0289319591a1baa246d0d1555ce4918"
        ),
        "sample_sha256": (
            "459e9caafd0d8cdf46af8b91dba8dcb28452b326f0d918c8b1f52105f3835d68"
        ),
        "selected_index_sha256": (
            "3381ea1bfb1af6f30103e11c564b90d4a2cf63629f7f222cdb4a94d5f712b415"
        ),
    },
    "qwen3-8b": {
        "hf_repo_id": "memset0/nemotron-mixed-800k-qwen3-8b-nothink",
        "hf_revision": "a6745ec5daae9698f22a312ee5a0306a4aa7788b",
        "expected_rows": 800000,
        "target_model_id": "Qwen/Qwen3-8B",
        "target_revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "canonical_sha256": (
            "f76885a747ca0a663911ade43639e544e8632108048cc82c70ecae203fe10ea1"
        ),
        "json_separators": "compact",
        "smoke_sha256": (
            "508768c87ba1ecdccef6b6abad30e8b54d812d55fe3e3110d87b3bbac0358cb8"
        ),
        "sample_sha256": (
            "02929af0450bf35274860d9eb3dfc42c7945f3b324288d92f0b08a719e05cfbb"
        ),
        "selected_index_sha256": (
            "bca76ec384e265f5aa6169efe57875487427b9f02fb93ab73689244b615b6eff"
        ),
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


def verify_data_registry(problems: list[str]) -> None:
    registry_path = ROOT / "dedit/data/datasets.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("schema_version") != 1:
        problems.append("dataset registry schema drifted")
    if registry.get("canonical_record", {}).get("message_value_coercion") != (
        "python_str"
    ):
        problems.append("canonical message-value coercion drifted")
    datasets = registry.get("datasets", {})
    if set(datasets) != set(EXPECTED_DATASETS):
        problems.append("dataset registry keys drifted")
        return

    for key, expected in EXPECTED_DATASETS.items():
        observed = datasets[key]
        for field in (
            "hf_repo_id",
            "hf_revision",
            "expected_rows",
            "target_model_id",
            "target_revision",
        ):
            if observed.get(field) != expected[field]:
                problems.append(f"{key}: dataset {field} drifted")
        if observed.get("parquet_glob") != "data/train-*.parquet":
            problems.append(f"{key}: Parquet file selection drifted")
        if observed.get("enable_thinking") is not False:
            problems.append(f"{key}: thinking setting drifted")
        if observed.get("chat_template") != "qwen":
            problems.append(f"{key}: chat template drifted")
        if observed.get("aggregate_license") != (
            "not_declared_in_the_public_dataset_card"
        ):
            problems.append(f"{key}: aggregate license status drifted")

        canonical = observed.get("canonical_jsonl", {})
        if canonical.get("sha256") != expected["canonical_sha256"]:
            problems.append(f"{key}: canonical JSONL hash drifted")
        if canonical.get("json_separators") != expected["json_separators"]:
            problems.append(f"{key}: canonical serialization drifted")

        smoke = observed.get("smoke_sample", {})
        if smoke.get("rows") != 16:
            problems.append(f"{key}: source smoke row count drifted")
        if smoke.get("selection") != "first_rows_in_source_order":
            problems.append(f"{key}: source smoke selection drifted")
        if smoke.get("sha256") != expected["smoke_sha256"]:
            problems.append(f"{key}: source smoke hash drifted")

        sample = observed.get("paper_sample", {})
        if sample.get("rows") != 200000 or sample.get("seed") != 42:
            problems.append(f"{key}: paper sample size or seed drifted")
        if sample.get("algorithm") != "python_random_sample_line_indices_v1":
            problems.append(f"{key}: paper sample algorithm drifted")
        if sample.get("order") != "original_input_order":
            problems.append(f"{key}: paper sample order drifted")
        if sample.get("sha256") != expected["sample_sha256"]:
            problems.append(f"{key}: paper sample hash drifted")
        if sample.get("selected_index_sha256") != (expected["selected_index_sha256"]):
            problems.append(f"{key}: selected-index hash drifted")

    source_counts = datasets["qwen3-8b"].get("source_counts", {})
    if sum(source_counts.values()) != datasets["qwen3-8b"]["expected_rows"]:
        problems.append("qwen3-8b source counts do not sum to the dataset rows")

    smoke_path = ROOT / "dedit/data/smoke/synthetic_conversations.jsonl"
    smoke_rows = smoke_path.read_text(encoding="utf-8").splitlines()
    if len(smoke_rows) != 8:
        problems.append("synthetic smoke data must contain exactly 8 rows")
    for index, line in enumerate(smoke_rows):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"synthetic smoke row {index} is invalid JSON")
            continue
        if list(record) != ["conversations"]:
            problems.append(f"synthetic smoke row {index} fields drifted")
            continue
        messages = record["conversations"]
        if not isinstance(messages, list) or [
            message.get("role") for message in messages
        ] != ["user", "assistant"]:
            problems.append(f"synthetic smoke row {index} role pattern drifted")
            continue
        if any(
            list(message) != ["role", "content"]
            or not isinstance(message.get("content"), str)
            for message in messages
        ):
            problems.append(f"synthetic smoke row {index} message schema drifted")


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


def verify_target_registry(problems: list[str]) -> None:
    path = ROOT / "dedit/configs/targets.json"
    registry = json.loads(path.read_text(encoding="utf-8"))
    if registry.get("schema_version") != 1:
        problems.append("target registry schema drifted")
    targets = registry.get("targets", {})
    if set(targets) != set(EXPECTED_DATASETS):
        problems.append("target registry keys drifted")
        return
    for key, target in targets.items():
        expected = EXPECTED_DATASETS[key]
        if target.get("model_id") != expected["target_model_id"]:
            problems.append(f"{key}: target model ID drifted")
        if target.get("revision") != expected["target_revision"]:
            problems.append(f"{key}: target revision drifted")
        if re.fullmatch(r"[0-9a-f]{64}", target.get("config_sha256", "")) is None:
            problems.append(f"{key}: target config digest is invalid")


def main() -> int:
    required = [
        ROOT / "README.md",
        ROOT / "agent_readme.md",
        ROOT / "docs/INSTALL.md",
        ROOT / "docs/ARTIFACT_MAP.md",
        ROOT / "docs/REPRODUCIBILITY.md",
        ROOT / "scripts/train_dflash.py",
        ROOT / "specforge/core/dflash.py",
        ROOT / "specforge/training_steps.py",
        ROOT / "dedit/checkpoints/README.md",
        ROOT / "dedit/configs/targets.json",
        ROOT / "dedit/data/datasets.json",
        ROOT / "dedit/data/smoke/synthetic_conversations.jsonl",
        ROOT / "dedit/scripts/prepare_training_data.py",
        ROOT / "dedit/scripts/resolve_target_snapshot.py",
        ROOT / "dedit/scripts/smoke_train.sh",
        ROOT / "dedit/scripts/train_dedit.sh",
        ROOT / "dedit/scripts/train_paper_qwen3_4b_w16.sh",
        ROOT / "dedit/scripts/train_paper_qwen3_4b_w32.sh",
        ROOT / "dedit/scripts/train_paper_qwen3_8b_w16.sh",
        ROOT / "dedit/scripts/train_paper_qwen3_8b_w32.sh",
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
        ROOT / "dedit/artifacts/paper_figures/paper_figure_data.json",
        ROOT / "dedit/artifacts/paper_figures/plot_diagrams.py",
        ROOT / "dedit/artifacts/paper_figures/plot_results.py",
        ROOT / "dedit/artifacts/paper_figures/render_all.py",
        ROOT / "dedit/artifacts/paper_figures/requirements.txt",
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
    verify_data_registry(problems)
    verify_target_registry(problems)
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
