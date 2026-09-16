#!/usr/bin/env bash
set -euo pipefail

: "${MODE:?set MODE}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"
: "${RUN_KIND:?set RUN_KIND to smoke or full}"

BUNDLE_DIR=${BUNDLE_DIR:-/fsx/yuglongx/experiments/m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1}
BASE_REPO=${BASE_REPO:-/fsx/yuglongx/SpecForge}
SOURCE_DIR=${SOURCE_DIR:-/fsx/yuglongx/SpecForge_domino_editor_20260724}
SOURCE_COMMIT=8b88ca8622bc5e3451ffe8246069a1b0389527d9
VENV_DIR=${VENV_DIR:-$BASE_REPO/.venv}
PROPOSAL_CHECKPOINT=${PROPOSAL_CHECKPOINT:-$BASE_REPO/outputs/paper_closure_eval_ckpts_20260806_v1/dflash_100k}
PROPOSAL_SHA256=2c40ecbb74fee5f23614dd552a96f9313e6fddc27e8857b9868009b88ec492bb
TRAINABLE_INIT=${TRAINABLE_INIT:-$BASE_REPO/checkpoints/fresh_init_editor_5l_seed42_20260819_v1/dflash_b16}
TRAINABLE_INIT_SHA256=b2b8c52e70c2525c0aaeddfa66ec6215f086236e3f62d349b8482b668db0a41a
DRAFT_CONFIG=$BUNDLE_DIR/qwen3-4b-dflash-5l5h.json
FULL_DATA=$BASE_REPO/cache/dataset/qwen3-4b-100k.jsonl
FULL_DATA_SHA256=95809f4c6df0446952d03b572b796f3a63d593d76cca247c58b55b4ac99386c7
SMOKE_DATA=$BASE_REPO/cache/dataset/qwen3-4b-100k-smoke16.jsonl
SMOKE_DATA_SHA256=91106d71e5c5b9ddbf5ed78fc22654a341a9b5a53bccada9924e3d4db303e47f
NUM_GPUS=${NUM_GPUS:-8}
RESUME=${RESUME:-0}

case "$MODE" in
  t2t_only|joint_fixed|gt_t2t_only|gt_joint_fixed)
    ;;
  *)
    printf 'unknown MODE: %s\n' "$MODE" >&2
    exit 2
    ;;
esac

case "$RUN_KIND" in
  smoke)
    DATA_PATH=$SMOKE_DATA
    DATA_SHA256=$SMOKE_DATA_SHA256
    NUM_EPOCHS=1
    MAX_STEPS=2
    EXPECTED_TOTAL_STEPS=2
    SAVE_STEPS=2
    LOG_INTERVAL=1
    ;;
  full)
    DATA_PATH=$FULL_DATA
    DATA_SHA256=$FULL_DATA_SHA256
    NUM_EPOCHS=6
    MAX_STEPS=73326
    EXPECTED_TOTAL_STEPS=73326
    SAVE_STEPS=12221,36663,73326
    LOG_INTERVAL=10
    ;;
  *)
    printf 'unknown RUN_KIND: %s\n' "$RUN_KIND" >&2
    exit 2
    ;;
esac

test -x "$VENV_DIR/bin/torchrun"
test -f "$DATA_PATH"
test -f "$DRAFT_CONFIG"
test -f "$PROPOSAL_CHECKPOINT/model.safetensors"
test -f "$TRAINABLE_INIT/model.safetensors"
test -f "$TRAINABLE_INIT/FRESH_INIT.json"
test -f "$BUNDLE_DIR/SOURCE_MANIFEST.sha256"
test "$(git -C "$SOURCE_DIR" rev-parse HEAD)" = "$SOURCE_COMMIT"
test -z "$(git -C "$SOURCE_DIR" status --short)"
printf '%s  %s\n' "$DATA_SHA256" "$DATA_PATH" | sha256sum -c -

(cd "$BUNDLE_DIR" && sha256sum -c SOURCE_MANIFEST.sha256)
"$VENV_DIR/bin/python" "$BUNDLE_DIR/verify_training_setup.py" \
  --proposal-checkpoint "$PROPOSAL_CHECKPOINT" \
  --trainable-init "$TRAINABLE_INIT" \
  --trainable-init-sha256 "$TRAINABLE_INIT_SHA256" \
  --draft-config "$DRAFT_CONFIG" \
  --gt-preserve-threshold 0.5

if [[ -e "$OUTPUT_DIR" && "$RESUME" != 1 ]]; then
  printf 'output already exists: %s\n' "$OUTPUT_DIR" >&2
  exit 3
fi
mkdir -p "$OUTPUT_DIR"
cp "$BUNDLE_DIR/SOURCE_MANIFEST.sha256" "$OUTPUT_DIR/"
cp "$BUNDLE_DIR/README.md" "$OUTPUT_DIR/"
cp "$TRAINABLE_INIT/FRESH_INIT.json" "$OUTPUT_DIR/STEP0_FRESH_INIT.json"
sha256sum "$DATA_PATH" > "$OUTPUT_DIR/DATA.sha256"

export PYTHONPATH="$SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$VENV_DIR/bin:$PATH"
export HF_HOME=${HF_HOME:-/fsx/yuglongx/hf_cache}
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_CACHE_DIR=$BASE_REPO/cache/compiled_kernels
export SPECFORGE_DATA_NUM_PROC=8

M2T_LOSS_WEIGHT=0
if [[ "$MODE" == joint_fixed || "$MODE" == gt_joint_fixed ]]; then
  M2T_LOSS_WEIGHT=1
fi
CANVAS=raw_frozen_A_argmax
if [[ "$MODE" == gt_t2t_only || "$MODE" == gt_joint_fixed ]]; then
  CANVAS=gt_preserve_frozen_A_confidence
fi

printf '%s\n' \
  "experiment=m2t_t2t_gt_preserve_2x2_ce_5l_100k" \
  "comparison=raw_vs_gt_preserve_x_t2t_only_vs_joint_fixed" \
  "mode=$MODE" \
  "run_kind=$RUN_KIND" \
  "host=$(hostname)" \
  "slurm_job_id=${SLURM_JOB_ID:-unset}" \
  "source_dir=$SOURCE_DIR" \
  "source_commit=$SOURCE_COMMIT" \
  "source_status=clean" \
  "output=$OUTPUT_DIR" \
  "data=$DATA_PATH" \
  "data_sha256=$DATA_SHA256" \
  "target_model=Qwen/Qwen3-4B" \
  "proposal_checkpoint=$PROPOSAL_CHECKPOINT" \
  "proposal_model_sha256=$PROPOSAL_SHA256" \
  "trainable_init=$TRAINABLE_INIT" \
  "trainable_init_sha256=$TRAINABLE_INIT_SHA256" \
  "trainable_initialization=standard_untrained_dflash_5l_seed42" \
  "trainable_layers=5" \
  "trainable_parameters=537427200" \
  "target_layer_ids=1,9,17,25,33" \
  "proposal_tokens=15" \
  "block_size=16" \
  "num_anchors=256" \
  "anchor_seed=314159" \
  "proposal_policy=frozen_A_on_policy" \
  "proposal_confidence=frozen_A_softmax_maxprob" \
  "t2t_canvas=$CANVAS" \
  "gt_preserve_threshold=0.5" \
  "gt_preserve_high_conf_fill=ground_truth" \
  "gt_preserve_low_conf_fill=frozen_A_argmax" \
  "loss_scope=all_valid_non_anchor" \
  "m2t_loss_weight=$M2T_LOSS_WEIGHT" \
  "t2t_loss_weight=1" \
  "distribution_loss=pure_weighted_token_cross_entropy" \
  "loss_decay_gamma=7" \
  "learning_rate=6e-4" \
  "warmup_ratio=0.04" \
  "global_batch=$NUM_GPUS" \
  "num_epochs=$NUM_EPOCHS" \
  "max_steps=$MAX_STEPS" \
  "save_steps=$SAVE_STEPS" \
  "seed=42" \
  "precision=bf16" \
  "trajectory_path=$OUTPUT_DIR/trajectory.jsonl" \
  "trajectory_log_interval=$LOG_INTERVAL" \
  "dynamics_fields=train/gt_fill_rate,train/gt_overwrite_rate" \
  > "$OUTPUT_DIR/launch_manifest.txt"

RESUME_ARG=()
if [[ "$RESUME" == 1 ]]; then
  RESUME_ARG=(--resume)
fi

exec "$VENV_DIR/bin/torchrun" \
  --standalone \
  --nproc_per_node "$NUM_GPUS" \
  "$BUNDLE_DIR/train_matched_objective.py" \
  --mode "$MODE" \
  --target-model-path Qwen/Qwen3-4B \
  --target-model-backend sglang \
  --proposal-model-path "$PROPOSAL_CHECKPOINT" \
  --draft-config-path "$DRAFT_CONFIG" \
  --trainable-init-path "$TRAINABLE_INIT" \
  --train-data-path "$DATA_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --cache-dir "$BASE_REPO/cache" \
  --num-anchors 256 \
  --block-size 16 \
  --loss-decay-gamma 7 \
  --anchor-seed 314159 \
  --gt-preserve-threshold 0.5 \
  --num-epochs "$NUM_EPOCHS" \
  --max-steps "$MAX_STEPS" \
  --expected-total-steps "$EXPECTED_TOTAL_STEPS" \
  --expected-world-size "$NUM_GPUS" \
  --expected-global-batch "$NUM_GPUS" \
  --batch-size 1 \
  --accumulation-steps 1 \
  --learning-rate 6e-4 \
  --max-length 2048 \
  --warmup-ratio 0.04 \
  --max-grad-norm 1.0 \
  --seed 42 \
  --attention-backend sdpa \
  --log-interval "$LOG_INTERVAL" \
  --save-steps "$SAVE_STEPS" \
  --report-to none \
  --trust-remote-code \
  "${RESUME_ARG[@]}"
