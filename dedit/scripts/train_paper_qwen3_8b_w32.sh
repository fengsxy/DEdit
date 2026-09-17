#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_DATA:?set TRAIN_DATA to the pinned Qwen3-8B 200K JSONL}"
: "${INIT_CHECKPOINT:?set INIT_CHECKPOINT to the completed W16 checkpoint}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"
: "${NNODES:?set NNODES so NNODES * NPROC_PER_NODE = 16}"
: "${NPROC_PER_NODE:?set NPROC_PER_NODE so NNODES * NPROC_PER_NODE = 16}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

export TARGET_KEY=qwen3-8b
export DRAFT_CONFIG="$REPO_ROOT/dedit/configs/qwen3-8b-dedit-w32.json"
export TARGET_BACKEND=sglang
export BLOCK_SIZE=32
export NUM_ANCHORS=192
export LOSS_DECAY_GAMMA=15
export NUM_EPOCHS=1
export BATCH_SIZE=1
export ACCUMULATION_STEPS=1
export LEARNING_RATE=1e-4
export WARMUP_RATIO=0.04
export MAX_LENGTH=2048
export TP_SIZE=1
export EXPECTED_WORLD_SIZE=16
export EXPECTED_GLOBAL_BATCH=16
export STOP_AFTER_STEP=3000

exec "$SCRIPT_DIR/train_dedit.sh"
