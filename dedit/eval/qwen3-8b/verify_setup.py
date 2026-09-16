#!/usr/bin/env python3
"""Fail closed on Qwen3-8B CE evaluator inputs and checkpoint identity."""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
TARGET_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_LAYERS = [1, 9, 17, 25, 33]
MODEL_KEYS = ["ce_w32"]
SUITES = [
    "gsm8k",
    "math500",
    "aime25",
    "humaneval",
    "mbpp",
    "livecodebench",
    "mt-bench",
]
FULL_COUNTS = {
    "gsm8k": (1319, 1319),
    "math500": (500, 500),
    "aime25": (30, 30),
    "humaneval": (164, 164),
    "mbpp": (257, 257),
    "livecodebench": (1055, 1055),
    "mt-bench": (80, 160),
}
FROZEN_FILES = {
    "unified_eval.py":
        "a7d7aacef88600deccfdab3907f5ad855c0ad75f7e80b83405279d40f882e2a3",
    "gtp_graphed_multipass.py":
        "1a7695c631646c156cc9b0c8f8d5bc7c7106de224adf12ff89fcdccb2d27e508",
    "gtp_graphed_onepass.py":
        "c6407aaed741dd2c584a8f9eacf0036a21cf94d323d27e128bda4331fb342d4a",
    "w32_unified_eval.py":
        "00b91b476cb114a0d7bab0b61c4dee2a8ef04bba18bca95cb1def75404f38dfc",
    "manifests/full.json":
        "414ae4f6a3f59055103c4b29d8aaa400311164ef12a7ff92f27644623ed6438d",
    "manifests/screen.json":
        "065e9d273cadcfb92f8c7ec2118c1fc8cb00c2d4d44675df03e38520142e9c48",
}
EXPECTED_LAUNCH = {
    "ce_w32": {
        "comparison": "direct_qwen3_8b_w16_to_w32_ce_continuation",
        "initialization": "weights_only_from_qwen3_8b_gt_ce_800k_w16_final",
        "training_objective": "ce_p1_plus_ce_p2_all_valid_tokens",
        "distribution_loss": "disabled",
        "source_block_size": "16",
        "pre_w32_updates": "0",
        "slurm_job_id": "6939",
        "target_revision": TARGET_REVISION,
        "init_model_sha256":
            "12c0339e042e21492596d21864a3a6d9e8cfff988d5f38b5a85ff8293b0e1193",
        "optimizer_state_restored": "false",
        "scheduler_state_restored": "false",
    },
}
COMMON_W32_LAUNCH = {
    "block_size": "32",
    "num_anchors": "192",
    "loss_decay_gamma": "15",
    "w32_updates": "3000",
    "stop_after_step": "3000",
    "proposal_positions_per_sequence": "6144",
    "global_batch": "16",
    "planned_schedule_steps": "11891",
    "scheduler_plan": "one_full_epoch_on_sampled_200k",
    "schedule_truncates_loop_only": "true",
    "ce_alpha": "1.0",
    "l1_alpha": "0.0",
    "l1_scope": "all",
    "l1_pass": "both",
    "seed": "42",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def saved_arg(saved_args, name: str):
    if isinstance(saved_args, dict):
        return saved_args.get(name)
    return getattr(saved_args, name, None)


def parse_key_values(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or "=" not in line:
            continue
        name, value = line.split("=", 1)
        result[name] = value
    return result


def verify_manifest(path: Path, full: bool) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["target_revision"] != TARGET_REVISION:
        raise RuntimeError(f"{path}: target revision drifted")
    if set(data["suites"]) != set(FULL_COUNTS):
        raise RuntimeError(f"{path}: suite set drifted")
    for suite_name, (full_prompts, full_responses) in FULL_COUNTS.items():
        suite = data["suites"][suite_name]
        responses = sum(len(item["turns"]) for item in suite["prompts"])
        expected_prompts = full_prompts if full else 20
        expected_responses = (
            full_responses if full else (40 if suite_name == "mt-bench" else 20)
        )
        if int(suite["num_selected"]) != expected_prompts:
            raise RuntimeError(f"{path}: {suite_name} prompt count drifted")
        if responses != expected_responses:
            raise RuntimeError(f"{path}: {suite_name} response count drifted")


def verify_static() -> dict:
    for line in (HERE / "SOURCE_MANIFEST.sha256").read_text().splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        if sha256_file(HERE / relative) != expected:
            raise RuntimeError(f"{relative}: source manifest mismatch")
    for relative, expected in FROZEN_FILES.items():
        if sha256_file(HERE / relative) != expected:
            raise RuntimeError(f"{relative}: frozen input hash drifted")
    verify_manifest(HERE / "manifests/full.json", full=True)
    verify_manifest(HERE / "manifests/screen.json", full=False)
    baseline_sources()

    models = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    if list(models) != MODEL_KEYS:
        raise RuntimeError("model registry keys or order drifted")
    expected_windows = {"ce_w32": (32, 31, 192, 15.0)}
    for model_key, expected in expected_windows.items():
        item = models[model_key]
        observed = (
            int(item["window"]),
            int(item["k_draft"]),
            int(item["num_anchors"]),
            float(item["loss_decay_gamma"]),
        )
        if observed != expected:
            raise RuntimeError(f"{model_key}: registry geometry drifted")
        if int(item["global_step"]) != 3000 or int(item["epoch"]) != 0:
            raise RuntimeError(f"{model_key}: checkpoint boundary drifted")
    return {
        "status": "static_validated",
        "target_revision": TARGET_REVISION,
        "models": MODEL_KEYS,
        "full_prompts": sum(value[0] for value in FULL_COUNTS.values()),
        "full_responses": sum(value[1] for value in FULL_COUNTS.values()),
    }


def verify_checkpoint(model_key: str, item: dict) -> dict:
    checkpoint = Path(item["checkpoint"])
    paths = {
        "model": checkpoint / "model.safetensors",
        "config": checkpoint / "config.json",
        "implementation": checkpoint / "dflash.py",
        "state": checkpoint / "training_state.pt",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if paths["model"].stat().st_size != int(item["model_bytes"]):
        raise RuntimeError(f"{model_key}: checkpoint model size drifted")
    if paths["state"].stat().st_size < int(item["training_state_min_bytes"]):
        raise RuntimeError(f"{model_key}: training state is unexpectedly small")

    hashes = {
        name: sha256_file(path)
        for name, path in paths.items()
    }
    if hashes["config"] != item["config_sha256"]:
        raise RuntimeError(f"{model_key}: checkpoint config hash drifted")
    if hashes["implementation"] != item["dflash_sha256"]:
        raise RuntimeError(f"{model_key}: checkpoint implementation hash drifted")
    if item.get("model_sha256") and hashes["model"] != item["model_sha256"]:
        raise RuntimeError(f"{model_key}: checkpoint model hash drifted")

    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    expected_config = {
        "architectures": ["DFlashDraftModel"],
        "block_size": int(item["window"]),
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 5,
        "num_target_layers": 36,
        "vocab_size": 151936,
    }
    for name, expected in expected_config.items():
        if config.get(name) != expected:
            raise RuntimeError(
                f"{model_key}: config {name}={config.get(name)!r} "
                f"!= {expected!r}"
            )
    if config["dflash_config"]["target_layer_ids"] != TARGET_LAYERS:
        raise RuntimeError(f"{model_key}: target layers drifted")

    import torch

    state = torch.load(paths["state"], map_location="cpu", weights_only=False)
    if int(state["global_step"]) != int(item["global_step"]):
        raise RuntimeError(f"{model_key}: saved global step drifted")
    if int(state["epoch"]) != int(item["epoch"]):
        raise RuntimeError(f"{model_key}: saved epoch drifted")
    expected_args = {
        "block_size": int(item["window"]),
        "num_anchors": int(item["num_anchors"]),
        "loss_decay_gamma": float(item["loss_decay_gamma"]),
        "seed": 42,
        "ce_alpha": 1.0,
        "l1_alpha": 0.0,
    }
    expected_args.update({
        "oput_mode": "gt_guided",
        "oput_pass1_loss": "all",
        "oput_pass2_fill": "token",
        "oput_pass2_loss": "all",
        "l1_scope": "all",
        "l1_pass": "both",
        "learning_rate": 1e-4,
        "warmup_ratio": 0.04,
        "batch_size": 1,
        "accumulation_steps": 1,
        "stop_after_step": 3000,
        "num_epochs": 1,
    })
    for name, expected in expected_args.items():
        actual = saved_arg(state["args"], name)
        if actual != expected:
            raise RuntimeError(
                f"{model_key}: saved {name}={actual!r} != {expected!r}"
            )
    del state
    gc.collect()

    if model_key in EXPECTED_LAUNCH:
        launch = parse_key_values(checkpoint.parent / "launch_manifest.txt")
        for name, expected in {
            **COMMON_W32_LAUNCH,
            **EXPECTED_LAUNCH[model_key],
        }.items():
            if launch.get(name) != expected:
                raise RuntimeError(
                    f"{model_key}: launch {name}={launch.get(name)!r} "
                    f"!= {expected!r}"
                )

    return {
        "checkpoint": str(checkpoint),
        "model_bytes": paths["model"].stat().st_size,
        "training_state_bytes": paths["state"].stat().st_size,
        "hashes": hashes,
    }


def manifest_keys(manifest: dict, suite: str) -> collections.Counter:
    return collections.Counter(
        (
            int(prompt["original_index"]),
            turn_index,
            prompt["turns_sha256"],
        )
        for prompt in manifest["suites"][suite]["prompts"]
        for turn_index, _ in enumerate(prompt["turns"])
    )


def baseline_sources() -> dict[str, dict]:
    data = json.loads(
        (HERE / "baseline_sources.json").read_text(encoding="utf-8")
    )
    expected_protocol = {
        "target_revision": TARGET_REVISION,
        "temperature": 0,
        "enable_thinking": False,
        "max_new_tokens": 2048,
    }
    for name, expected in expected_protocol.items():
        if data.get(name) != expected:
            raise RuntimeError(f"baseline protocol {name} drifted")
    if set(data["suites"]) != set(SUITES):
        raise RuntimeError("baseline source suite set drifted")
    for suite, item in data["suites"].items():
        expected_responses = FULL_COUNTS[suite][1]
        if int(item["responses"]) != expected_responses:
            raise RuntimeError(f"{suite}: baseline response count drifted")
        if len(item["sha256"]) != 64:
            raise RuntimeError(f"{suite}: invalid baseline SHA-256")
        if not Path(item["path"]).is_absolute():
            raise RuntimeError(f"{suite}: baseline path must be absolute")
    return data["suites"]


def verify_baseline_cache() -> dict[str, dict]:
    manifest = json.loads(
        (HERE / "manifests/full.json").read_text(encoding="utf-8")
    )
    sources = baseline_sources()
    result = {}
    for suite in SUITES:
        source = sources[suite]
        path = Path(source["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        observed = collections.Counter(
            (
                int(row["original_index"]),
                int(row["turn_index"]),
                row["turns_sha256"],
            )
            for row in rows
        )
        expected = manifest_keys(manifest, suite)
        if observed != expected:
            raise RuntimeError(f"{suite}: baseline response identities drifted")
        actual_hash = sha256_file(path)
        if actual_hash != source["sha256"]:
            raise RuntimeError(f"{suite}: frozen baseline hash drifted")
        result[suite] = {
            "path": str(path),
            "responses": len(rows),
            "sha256": actual_hash,
        }
    return result


def write_runtime_manifests(
    output_root: Path,
    checkpoints: dict[str, dict],
    baselines: dict[str, dict],
) -> None:
    checkpoint_lines = []
    for model_key in MODEL_KEYS:
        item = checkpoints[model_key]
        checkpoint = Path(item["checkpoint"])
        for name, filename in (
            ("model", "model.safetensors"),
            ("config", "config.json"),
            ("implementation", "dflash.py"),
        ):
            checkpoint_lines.append(
                f"{item['hashes'][name]}  {checkpoint / filename}\n"
            )
    (output_root / "RUNTIME_CHECKPOINTS.sha256").write_text(
        "".join(checkpoint_lines), encoding="utf-8"
    )
    (output_root / "BASELINE_CACHE.sha256").write_text(
        "".join(
            f"{baselines[suite]['sha256']}  {baselines[suite]['path']}\n"
            for suite in SUITES
        ),
        encoding="utf-8",
    )


def verify_runtime(
    output_root: Path,
    run_kind: str,
    suite: str,
) -> dict:
    gate_path = output_root / "checkpoint_gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("status") != "checkpoint_gate_passed":
        raise RuntimeError("checkpoint gate did not pass")
    models = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    for model_key in MODEL_KEYS:
        item = models[model_key]
        checkpoint = Path(item["checkpoint"])
        expected = gate["checkpoints"][model_key]["hashes"]
        for name, filename in (
            ("model", "model.safetensors"),
            ("config", "config.json"),
            ("implementation", "dflash.py"),
        ):
            if sha256_file(checkpoint / filename) != expected[name]:
                raise RuntimeError(f"{model_key}: runtime {name} hash drifted")
    if run_kind == "full":
        baseline = gate["baseline_cache"][suite]
        if sha256_file(Path(baseline["path"])) != baseline["sha256"]:
            raise RuntimeError(f"{suite}: frozen baseline cache drifted")
    return {
        "status": "runtime_validated",
        "run_kind": run_kind,
        "suite": suite,
        "models": MODEL_KEYS,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--deep", action="store_true")
    mode.add_argument("--runtime", action="store_true")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-kind", choices=["screen", "full"])
    parser.add_argument("--suite", choices=SUITES)
    args = parser.parse_args()

    static = verify_static()
    if args.runtime:
        if not args.output_root or not args.run_kind or not args.suite:
            parser.error("--runtime requires --output-root, --run-kind, --suite")
        result = verify_runtime(
            args.output_root, args.run_kind, args.suite
        )
    elif args.deep:
        if not args.output_root:
            parser.error("--deep requires --output-root")
        models = json.loads(
            (HERE / "models.json").read_text(encoding="utf-8")
        )
        checkpoints = {
            model_key: verify_checkpoint(model_key, models[model_key])
            for model_key in MODEL_KEYS
        }
        baselines = verify_baseline_cache()
        write_runtime_manifests(args.output_root, checkpoints, baselines)
        result = {
            **static,
            "status": "checkpoint_gate_passed",
            "verified_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "checkpoints": checkpoints,
            "baseline_source_manifest": str(HERE / "baseline_sources.json"),
            "baseline_cache": baselines,
        }
        (args.output_root / "checkpoint_gate.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    else:
        result = static
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
