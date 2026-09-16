#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import torch


METRIC_RE = re.compile(
    r"Train - Step (?P<step>\d+).*?"
    r"Loss: (?P<loss>[-+0-9.eE]+), "
    r"CE: (?P<ce>[-+0-9.eE]+), "
    r"L1: (?P<l1>[-+0-9.eE]+), "
    r"Acc: (?P<acc>[-+0-9.eE]+), "
    r"L1 tokens: (?P<selected>[-+0-9.eE]+)"
)
INIT_CHECKPOINT = (
    "/fsx/yuglongx/SpecForge/outputs/"
    "qwen3_8b_gt_preserve_ce_only_800k_b16_a256_gb16_e6_20260807_v1/"
    "epoch_6_step_289692"
)
INIT_MODEL_SHA256 = (
    "12c0339e042e21492596d21864a3a6d9e8cfff988d5f38b5a85ff8293b0e1193"
)
DFLASH_SHA256 = (
    "0647322347399f302e2a8236cccfb6e837762915c1571a1f944d67bc8a4e7f2d"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, str]:
    values = {}
    for raw in path.read_text().splitlines():
        if raw:
            key, value = raw.split("=", 1)
            values[key] = value
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--expected-step", type=int, default=1)
    args = parser.parse_args()

    text = args.log.read_text(errors="replace")
    for failure in (
        "Traceback (most recent call last)",
        "CUDA out of memory",
        "ChildFailedError",
    ):
        if failure in text:
            raise SystemExit(f"smoke log contains failure: {failure}")
    required_log_messages = (
        "Loaded draft model weights-only initialization",
        "W16 -> W32",
        "optimizer/scheduler/global_step remain fresh",
        "Starting training from epoch 0, step 0",
        "Total training steps: 1",
        f"Training will stop after global step {args.expected_step}",
        "scheduler remains planned for 1 steps",
        f"Reached requested stop step {args.expected_step}",
    )
    for message in required_log_messages:
        if message not in text:
            raise SystemExit(f"smoke log missing gate evidence: {message}")

    rows = []
    for match in METRIC_RE.finditer(text):
        rows.append(
            {
                key: float(value) if key != "step" else int(value)
                for key, value in match.groupdict().items()
            }
        )
    if not rows:
        raise SystemExit("no separate CE/L1 metric rows found")
    if rows[-1]["step"] != args.expected_step:
        raise SystemExit(
            f"expected final logged step {args.expected_step}, got {rows[-1]['step']}"
        )
    for row in rows:
        for key in ("loss", "ce", "l1", "acc", "selected"):
            if not math.isfinite(row[key]):
                raise SystemExit(f"non-finite {key} at step {row['step']}")
        if not math.isclose(row["l1"], 0.0, abs_tol=1e-8):
            raise SystemExit(f"L1 contribution is nonzero at step {row['step']}")
        if not math.isclose(row["loss"], row["ce"], abs_tol=2e-4):
            raise SystemExit(
                f"CE-only loss mismatch at step {row['step']}: "
                f"{row['loss']} != {row['ce']}"
            )

    checkpoint = args.output_dir / f"epoch_0_step_{args.expected_step}"
    for filename in (
        "model.safetensors",
        "config.json",
        "training_state.pt",
        "dflash.py",
    ):
        if not (checkpoint / filename).is_file():
            raise SystemExit(f"missing smoke checkpoint artifact: {filename}")

    config = json.loads((checkpoint / "config.json").read_text())
    expected_config = {
        "block_size": 32,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 5,
        "max_window_layers": 5,
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            raise SystemExit(
                f"smoke checkpoint config {key} mismatch: "
                f"{config.get(key)!r} != {expected!r}"
            )
    if config.get("layer_types") != ["full_attention"] * 5:
        raise SystemExit("smoke checkpoint layer types mismatch")
    if sha256(checkpoint / "dflash.py") != DFLASH_SHA256:
        raise SystemExit("smoke checkpoint dflash.py SHA-256 mismatch")
    if sha256(checkpoint / "model.safetensors") == INIT_MODEL_SHA256:
        raise SystemExit("smoke model weights did not change from initialization")

    state = torch.load(
        checkpoint / "training_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    if state.get("global_step") != args.expected_step:
        raise SystemExit("smoke training_state global_step mismatch")
    if state.get("epoch") != 0:
        raise SystemExit("smoke training_state epoch mismatch")
    saved_args = vars(state["args"])
    expected_saved_args = {
        "num_epochs": 1,
        "batch_size": 1,
        "accumulation_steps": 1,
        "block_size": 32,
        "num_anchors": 192,
        "loss_decay_gamma": 15.0,
        "max_length": 2048,
        "learning_rate": 1e-4,
        "warmup_ratio": 0.04,
        "max_grad_norm": 1.0,
        "seed": 42,
        "attention_backend": "sdpa",
        "ce_alpha": 1.0,
        "l1_alpha": 0.0,
        "l1_scope": "all",
        "l1_pass": "both",
        "init_checkpoint": INIT_CHECKPOINT,
        "stop_after_step": args.expected_step,
        "resume": False,
    }
    for key, expected in expected_saved_args.items():
        if saved_args.get(key) != expected:
            raise SystemExit(
                f"saved training arg {key} mismatch: "
                f"{saved_args.get(key)!r} != {expected!r}"
            )

    manifest = read_manifest(args.output_dir / "launch_manifest.txt")
    expected_manifest = {
        "run_kind": "smoke",
        "comparison": "direct_qwen3_8b_w16_to_w32_ce_continuation",
        "initialization": "weights_only_from_qwen3_8b_gt_ce_800k_w16_final",
        "optimizer_state_restored": "false",
        "scheduler_state_restored": "false",
        "fresh_optimizer_scheduler": "true",
        "training_objective": "ce_p1_plus_ce_p2_all_valid_tokens",
        "distribution_loss": "disabled",
        "sample_size": "200000",
        "sample_seed": "42",
        "source_block_size": "16",
        "block_size": "32",
        "num_anchors": "192",
        "proposal_positions_per_sequence": "6144",
        "source_loss_decay_gamma": "7",
        "loss_decay_gamma": "15",
        "pre_w32_updates": "0",
        "w32_updates": str(args.expected_step),
        "nodes": "2",
        "world_size": "16",
        "global_batch": "16",
        "planned_schedule_steps": "1",
        "scheduler_plan": "one_epoch_on_smoke16",
        "schedule_truncates_loop_only": "true",
        "stop_after_step": str(args.expected_step),
        "expected_final_step": str(args.expected_step),
        "oput_pass1_loss": "all",
        "oput_pass2_fill": "token",
        "oput_pass2_loss": "all",
        "ce_alpha": "1.0",
        "l1_alpha": "0.0",
        "learning_rate": "1e-4",
    }
    for key, expected in expected_manifest.items():
        if manifest.get(key) != expected:
            raise SystemExit(
                f"smoke launch manifest {key} mismatch: "
                f"{manifest.get(key)!r} != {expected!r}"
            )
    if manifest.get("init_checkpoint") != INIT_CHECKPOINT:
        raise SystemExit("smoke manifest initialization checkpoint mismatch")
    if manifest.get("init_model_sha256") != INIT_MODEL_SHA256:
        raise SystemExit("smoke manifest initialization hash mismatch")

    for filename in (
        "DATA.sha256",
        "INIT_CHECKPOINT.sha256",
        "SOURCE_MANIFEST.sha256",
        "nemotron-mixed-800k-qwen3-8b-nothink-sample200k-seed42.jsonl.sample_manifest.json",
    ):
        if not (args.output_dir / filename).is_file():
            raise SystemExit(f"smoke output missing provenance file: {filename}")

    print(
        f"two-node Qwen3-8B CE W16-to-W32 smoke verified through step "
        f"{args.expected_step}: CE={rows[-1]['ce']:.4f}, "
        f"L1 contribution={rows[-1]['l1']:.4f}"
    )


if __name__ == "__main__":
    main()
