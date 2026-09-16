#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


BASE_COMMIT = "0d4f87a29ff335979be017075ce635019bf9abde"
TARGET_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_CONFIG_SHA256 = (
    "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30"
)
TARGET_INDEX_SHA256 = (
    "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc"
)
INPUT_DATA_SHA256 = (
    "f76885a747ca0a663911ade43639e544e8632108048cc82c70ecae203fe10ea1"
)
INPUT_DATA_ROWS = 800000
SAMPLE_ROWS = 200000
SAMPLE_SEED = 42
SAMPLE_SHA256 = (
    "02929af0450bf35274860d9eb3dfc42c7945f3b324288d92f0b08a719e05cfbb"
)
SAMPLE_INDEX_SHA256 = (
    "bca76ec384e265f5aa6169efe57875487427b9f02fb93ab73689244b615b6eff"
)
SMOKE_DATA_SHA256 = (
    "508768c87ba1ecdccef6b6abad30e8b54d812d55fe3e3110d87b3bbac0358cb8"
)
SMOKE_DATA_ROWS = 16
INIT_MODEL_SHA256 = (
    "12c0339e042e21492596d21864a3a6d9e8cfff988d5f38b5a85ff8293b0e1193"
)
INIT_CONFIG_SHA256 = (
    "211aaca6a6ca15ccc4136d2533cd859ff010fe909212b92a13798702e2829e97"
)
UPSTREAM_TRAIN_SHA256 = (
    "bc46acbefba8533659344a70f9aa2ab24d95b8d1d2919445848494ea515a5acc"
)
PATCHED_TRAIN_SHA256 = (
    "d398f9a365f1a75814026de5a45f33ee7c973dc1d29d94d8a7ff4560fdbc7d60"
)
SOURCE_FILES = {
    "specforge/modeling/draft/dflash.py": (
        "0647322347399f302e2a8236cccfb6e837762915c1571a1f944d67bc8a4e7f2d"
    ),
    "specforge/core/dflash.py": (
        "8ec371aab8d0fdb8b8dce9582e82f813304c6cad574da6d95e26f2b525eb1aa4"
    ),
    "specforge/modeling/target/dflash_target_model.py": (
        "5cde896f02f6873f5cec6781683c9fa7cf8d073fefc8026170ca7f8294c06b0d"
    ),
    "specforge/modeling/target/sglang_backend/utils.py": (
        "359e73e6243014b777447fb1172b2fbecb2daba8fda48c8f72c30e9e27a7aeb2"
    ),
}
ARCH_FIELDS = [
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "num_target_layers",
    "vocab_size",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_rows(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def require_needles(name: str, text: str, needles) -> None:
    missing = [needle for needle in needles if needle not in text]
    if missing:
        raise SystemExit(f"{name} missing required settings: {missing}")


def verify_init_checkpoint(path: Path, target_config: dict) -> None:
    model_path = path / "model.safetensors"
    config_path = path / "config.json"
    if sha256(model_path) != INIT_MODEL_SHA256:
        raise SystemExit("Qwen3-8B CE W16 initialization model SHA-256 mismatch")
    if sha256(config_path) != INIT_CONFIG_SHA256:
        raise SystemExit("Qwen3-8B CE W16 initialization config SHA-256 mismatch")

    config = json.loads(config_path.read_text())
    if config.get("block_size") != 16:
        raise SystemExit("Qwen3-8B CE W16 initialization block size mismatch")
    if config.get("num_hidden_layers") != 5:
        raise SystemExit("Qwen3-8B CE W16 initialization is not five-layer")
    if config.get("dflash_config", {}).get("target_layer_ids") != [
        1,
        9,
        17,
        25,
        33,
    ]:
        raise SystemExit("Qwen3-8B CE W16 initialization target layers mismatch")
    for field in ARCH_FIELDS:
        if config.get(field) != target_config.get(field):
            raise SystemExit(f"initialization architecture mismatch for {field}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--input-data-path", type=Path, required=True)
    parser.add_argument("--sampled-data-path", type=Path, required=True)
    parser.add_argument("--sample-manifest", type=Path, required=True)
    parser.add_argument("--smoke-data-path", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--target-model-path", type=Path, required=True)
    args = parser.parse_args()

    upstream_train = args.bundle_dir / "source/scripts/train_dflash_upstream.py"
    patched_train = args.bundle_dir / "source/scripts/train_dflash.py"
    live_train = args.source_dir / "scripts/train_dflash.py"
    if sha256(upstream_train) != UPSTREAM_TRAIN_SHA256:
        raise SystemExit("vendored upstream training entrypoint hash mismatch")
    if sha256(live_train) != UPSTREAM_TRAIN_SHA256:
        raise SystemExit("isolated source training entrypoint drifted")
    if sha256(patched_train) != PATCHED_TRAIN_SHA256:
        raise SystemExit("patched stop-after-step entrypoint hash mismatch")

    for relative, expected_hash in SOURCE_FILES.items():
        bundle_path = args.bundle_dir / "source" / relative
        source_path = args.source_dir / relative
        if sha256(bundle_path) != expected_hash:
            raise SystemExit(f"vendored source hash mismatch: {relative}")
        if sha256(source_path) != expected_hash:
            raise SystemExit(f"isolated source drifted: {relative}")

    source_commit = subprocess.check_output(
        ["git", "-C", str(args.source_dir), "rev-parse", "HEAD"],
        text=True,
    ).rstrip()
    if source_commit != BASE_COMMIT:
        raise SystemExit(
            f"source base commit mismatch: expected {BASE_COMMIT}, got {source_commit}"
        )
    source_status = subprocess.check_output(
        [
            "git",
            "-C",
            str(args.source_dir),
            "status",
            "--short",
            "--untracked-files=no",
        ],
        text=True,
    ).rstrip()
    changed_paths = {
        line[3:]
        for line in source_status.splitlines()
        if len(line) >= 4
    }
    expected_changed_paths = {
        "scripts/train_dflash.py",
        "specforge/core/dflash.py",
        "specforge/modeling/target/dflash_target_model.py",
    }
    if changed_paths != expected_changed_paths:
        raise SystemExit(
            "isolated source patch set mismatch: "
            f"{sorted(changed_paths)} != {sorted(expected_changed_paths)}"
        )
    if any(line[:2] != " M" for line in source_status.splitlines()):
        raise SystemExit(f"unexpected source status mode:\n{source_status}")

    w32_config = json.loads(
        (args.bundle_dir / "configs/qwen3-8b-dflash-w32.json").read_text()
    )
    expected_config = {
        "block_size": 32,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 5,
        "num_target_layers": 36,
        "vocab_size": 151936,
        "max_window_layers": 5,
    }
    for key, expected in expected_config.items():
        if w32_config.get(key) != expected:
            raise SystemExit(
                f"W32 config {key} mismatch: expected {expected}, "
                f"got {w32_config.get(key)}"
            )
    if w32_config.get("dflash_config", {}).get("target_layer_ids") != [
        1,
        9,
        17,
        25,
        33,
    ]:
        raise SystemExit("W32 target_layer_ids mismatch")
    if w32_config.get("layer_types") != ["full_attention"] * 5:
        raise SystemExit("W32 config must have five full-attention layers")

    launcher = (args.bundle_dir / "run_w32_3k.sh").read_text()
    require_needles(
        "launcher",
        launcher,
        [
            "EXPECTED_NODES=2",
            "EXPECTED_GLOBAL_BATCH=16",
            "--nnodes \"$NUM_NODES\"",
            "\"$TRAIN_ENTRY\"",
            "--init-checkpoint \"$INIT_CHECKPOINT\"",
            "--block-size 32",
            "--num-anchors 192",
            "--loss-decay-gamma 15",
            "--stop-after-step \"$STOP_AFTER_STEP\"",
            "STOP_AFTER_STEP=3000",
            "EXPECTED_SCHEDULE_STEPS=11891",
            "--oput-mode gt_guided",
            "--oput-conf-threshold 0.5",
            "--oput-pass1-loss all",
            "--oput-pass2-fill token",
            "--oput-pass2-loss all",
            "--pass1-attention-mode bidirectional",
            "--pass2-attention-mode bidirectional",
            "--ce-alpha 1.0",
            "--l1-alpha 0.0",
            "--l1-scope all",
            "--l1-pass both",
            "--learning-rate 1e-4",
            "--max-length 2048",
            "--warmup-ratio 0.04",
            "--max-grad-norm 1.0",
            "--seed 42",
            "--attention-backend sdpa",
            "--chat-template qwen",
            "sample_size=200000",
            "sample_seed=42",
            "optimizer_state_restored=false",
            "scheduler_state_restored=false",
            "training_objective=ce_p1_plus_ce_p2_all_valid_tokens",
        ],
    )
    if re.search(r"(^|\s)--resume(\s|$)", launcher):
        raise SystemExit("weights-only launcher must not pass --resume")

    smoke_slurm = (args.bundle_dir / "slurm_smoke.sbatch").read_text()
    full_slurm = (args.bundle_dir / "slurm_full.sbatch").read_text()
    for name, text in (("smoke Slurm", smoke_slurm), ("full Slurm", full_slurm)):
        require_needles(
            name,
            text,
            [
                "#SBATCH --nodes=2",
                "#SBATCH --ntasks-per-node=1",
                "#SBATCH --gres=gpu:8",
                "assert_clean_nodes",
                "tests/test_sample_jsonl.py",
                "tests/test_l1_loss.py",
                "tests/test_attention_masks.py",
            ],
        )
    require_needles(
        "smoke gate",
        smoke_slurm,
        ["RUN_KIND=smoke", "verify_smoke_output.py", "--expected-step 1"],
    )
    require_needles(
        "full gates",
        full_slurm,
        [
            "SMOKE_OUTPUT_DIR",
            "SMOKE_LOG_PATH",
            "verify_smoke_output.py",
            "RUN_KIND=full",
            "verify_full_output.py",
            "--expected-step 3000",
        ],
    )
    require_needles(
        "training submitter",
        (args.bundle_dir / "submit_training.sh").read_text(),
        [
            "--dependency=afterok:",
            "SMOKE_JOB_ID",
            "FULL_JOB_ID",
            "NODELIST",
        ],
    )
    require_needles(
        "source staging",
        (args.bundle_dir / "stage_source.sh").read_text(),
        ["worktree add --detach", BASE_COMMIT],
    )

    train = patched_train.read_text()
    require_needles(
        "patched training entrypoint",
        train,
        [
            '"--stop-after-step"',
            "--stop-after-step must be positive",
            "scheduler remains planned for",
            "Reached requested stop step",
            "global_step % args.save_interval != 0",
            '"--init-checkpoint"',
            "--resume and --init-checkpoint are mutually exclusive",
            "optimizer/scheduler/global_step remain fresh",
            "teacher_last_hidden_states = None",
            "if args.l1_alpha > 0:",
            '"--ce-alpha"',
            '"--l1-alpha"',
        ],
    )

    core = (args.bundle_dir / "source/specforge/core/dflash.py").read_text()
    require_needles(
        "CE-preserving objective core",
        core,
        [
            "if l1_alpha == 0.0 and ce_alpha == 1.0:",
            "return ce_loss",
            "if self.l1_alpha > 0:",
            "return loss, accuracy, metrics",
        ],
    )

    if sha256(args.input_data_path) != INPUT_DATA_SHA256:
        raise SystemExit("800K input data SHA-256 mismatch")
    if count_rows(args.input_data_path) != INPUT_DATA_ROWS:
        raise SystemExit("800K input data row-count mismatch")

    sample_manifest = json.loads(args.sample_manifest.read_text())
    expected_sample_metadata = {
        "algorithm": "python_random_sample_line_indices_v1",
        "input_rows": INPUT_DATA_ROWS,
        "input_sha256": INPUT_DATA_SHA256,
        "output_rows": SAMPLE_ROWS,
        "output_sha256": SAMPLE_SHA256,
        "sample_size": SAMPLE_ROWS,
        "seed": SAMPLE_SEED,
        "selected_index_sha256": SAMPLE_INDEX_SHA256,
        "order": "original_input_order",
    }
    for key, expected in expected_sample_metadata.items():
        if sample_manifest.get(key) != expected:
            raise SystemExit(
                f"sample manifest {key} mismatch: "
                f"{sample_manifest.get(key)!r} != {expected!r}"
            )
    if count_rows(args.sampled_data_path) != SAMPLE_ROWS:
        raise SystemExit("sampled data row-count mismatch")
    if sha256(args.sampled_data_path) != SAMPLE_SHA256:
        raise SystemExit("sampled data SHA-256 mismatch")
    if sha256(args.smoke_data_path) != SMOKE_DATA_SHA256:
        raise SystemExit("smoke data SHA-256 mismatch")
    if count_rows(args.smoke_data_path) != SMOKE_DATA_ROWS:
        raise SystemExit("smoke data row-count mismatch")

    if args.target_model_path.name != TARGET_REVISION:
        raise SystemExit("Qwen3-8B target revision mismatch")
    target_config_path = args.target_model_path / "config.json"
    target_index_path = args.target_model_path / "model.safetensors.index.json"
    if sha256(target_config_path) != TARGET_CONFIG_SHA256:
        raise SystemExit("Qwen3-8B target config SHA-256 mismatch")
    if sha256(target_index_path) != TARGET_INDEX_SHA256:
        raise SystemExit("Qwen3-8B target index SHA-256 mismatch")
    target_config = json.loads(target_config_path.read_text())
    for key, expected in {
        "model_type": "qwen3",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 151936,
    }.items():
        if target_config.get(key) != expected:
            raise SystemExit(f"Qwen3-8B target {key} mismatch")

    verify_init_checkpoint(args.init_checkpoint, w32_config)

    print(
        "verified Qwen3-8B GT-Preserve CE direct W16-to-W32 "
        "experiment: weights-only fresh optimizer, W32/A192/gamma15, "
        "all-token P1/P2 CE, L1 disabled, exact step-3000 stop"
    )


if __name__ == "__main__":
    main()
