#!/usr/bin/env bash
set -euo pipefail

: "${TARGET_KEY:?set TARGET_KEY to qwen3-4b or qwen3-8b}"
: "${TRAIN_DATA:?set TRAIN_DATA to the prepared 16-row source smoke JSONL}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

case "$TARGET_KEY" in
  qwen3-4b)
    DRAFT_CONFIG="$REPO_ROOT/dedit/configs/qwen3-4b-dedit-w16.json"
    ;;
  qwen3-8b)
    DRAFT_CONFIG="$REPO_ROOT/dedit/configs/qwen3-8b-dedit-w16.json"
    ;;
  *)
    printf 'unsupported TARGET_KEY: %s\n' "$TARGET_KEY" >&2
    exit 2
    ;;
esac

export DRAFT_CONFIG
export TARGET_BACKEND=hf
export BLOCK_SIZE=16
export NUM_ANCHORS=8
export LOSS_DECAY_GAMMA=7
export NUM_EPOCHS=1
export BATCH_SIZE=1
export ACCUMULATION_STEPS=1
export LEARNING_RATE=6e-4
export WARMUP_RATIO=0
export MAX_LENGTH=2048
export NPROC_PER_NODE=1
export NNODES=1
export TP_SIZE=1
export EXPECTED_WORLD_SIZE=1
export EXPECTED_GLOBAL_BATCH=1
export STOP_AFTER_STEP=1
export DATALOADER_NUM_WORKERS=0
export BUILD_DATASET_NUM_PROC=1

exec "$SCRIPT_DIR/train_dedit.sh"
