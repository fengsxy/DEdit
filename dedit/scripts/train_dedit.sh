#!/usr/bin/env bash
set -euo pipefail

: "${TARGET_MODEL:?set TARGET_MODEL, for example Qwen/Qwen3-4B}"
: "${DRAFT_CONFIG:?set DRAFT_CONFIG to a DEdit config JSON}"
: "${TRAIN_DATA:?set TRAIN_DATA to target-aligned JSONL}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

TORCHRUN_BIN=${TORCHRUN_BIN:-torchrun}
TARGET_BACKEND=${TARGET_BACKEND:-hf}
BLOCK_SIZE=${BLOCK_SIZE:-16}
NUM_ANCHORS=${NUM_ANCHORS:-256}
LOSS_DECAY_GAMMA=${LOSS_DECAY_GAMMA:-7}
NUM_EPOCHS=${NUM_EPOCHS:-6}
BATCH_SIZE=${BATCH_SIZE:-1}
ACCUMULATION_STEPS=${ACCUMULATION_STEPS:-1}
LEARNING_RATE=${LEARNING_RATE:-6e-4}
WARMUP_RATIO=${WARMUP_RATIO:-0.04}
MAX_LENGTH=${MAX_LENGTH:-2048}
SEED=${SEED:-42}
NPROC_PER_NODE=${NPROC_PER_NODE:-1}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
ATTENTION_BACKEND=${ATTENTION_BACKEND:-sdpa}

args=(
  "$REPO_ROOT/scripts/train_dflash.py"
  --target-model-path "$TARGET_MODEL"
  --target-model-backend "$TARGET_BACKEND"
  --draft-config-path "$DRAFT_CONFIG"
  --train-data-path "$TRAIN_DATA"
  --output-dir "$OUTPUT_DIR"
  --block-size "$BLOCK_SIZE"
  --num-anchors "$NUM_ANCHORS"
  --loss-type dflash
  --loss-decay-gamma "$LOSS_DECAY_GAMMA"
  --num-epochs "$NUM_EPOCHS"
  --batch-size "$BATCH_SIZE"
  --accumulation-steps "$ACCUMULATION_STEPS"
  --learning-rate "$LEARNING_RATE"
  --max-length "$MAX_LENGTH"
  --warmup-ratio "$WARMUP_RATIO"
  --max-grad-norm 1.0
  --seed "$SEED"
  --chat-template qwen
  --attention-backend "$ATTENTION_BACKEND"
  --pass1-attention-mode bidirectional
  --pass2-attention-mode bidirectional
  --report-to none
  --oput
  --oput-mode gt_guided
  --oput-conf-threshold 0.5
  --oput-pass1-loss all
  --oput-pass2-fill token
  --oput-pass2-loss all
  --ce-alpha 1.0
  --l1-alpha 0.0
  --l1-scope all
  --l1-pass both
  --l1-token-chunk-size 64
)

if [[ -n "${INIT_CHECKPOINT:-}" ]]; then
  args+=(--init-checkpoint "$INIT_CHECKPOINT")
fi
if [[ -n "${STOP_AFTER_STEP:-}" ]]; then
  args+=(--stop-after-step "$STOP_AFTER_STEP")
  args+=(--save-interval "$STOP_AFTER_STEP")
fi
if [[ -n "${CACHE_DIR:-}" ]]; then
  args+=(--cache-dir "$CACHE_DIR")
fi

exec "$TORCHRUN_BIN" \
  --nnodes "$NNODES" \
  --nproc_per_node "$NPROC_PER_NODE" \
  --node_rank "$NODE_RANK" \
  --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" \
  "${args[@]}"
