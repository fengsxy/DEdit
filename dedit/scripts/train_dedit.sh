#!/usr/bin/env bash
set -euo pipefail

: "${TARGET_KEY:?set TARGET_KEY to qwen3-4b or qwen3-8b}"
: "${DRAFT_CONFIG:?set DRAFT_CONFIG to a DEdit config JSON}"
: "${TRAIN_DATA:?set TRAIN_DATA to target-aligned JSONL}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

PYTHON=${PYTHON:-python}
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
TP_SIZE=${TP_SIZE:-1}
ATTENTION_BACKEND=${ATTENTION_BACKEND:-sdpa}
CACHE_DIR=${CACHE_DIR:-$OUTPUT_DIR/cache}
TARGET_SNAPSHOT_METADATA=${TARGET_SNAPSHOT_METADATA:-$OUTPUT_DIR/target_snapshot.node${NODE_RANK}.json}

for name in NPROC_PER_NODE NNODES TP_SIZE BATCH_SIZE ACCUMULATION_STEPS; do
  value=${!name}
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s must be a positive integer, got %s\n' "$name" "$value" >&2
    exit 2
  fi
done
for name in EXPECTED_WORLD_SIZE EXPECTED_GLOBAL_BATCH; do
  if [[ -n "${!name:-}" && ! "${!name}" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s must be a positive integer, got %s\n' "$name" "${!name}" >&2
    exit 2
  fi
done

WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
if (( WORLD_SIZE % TP_SIZE != 0 )); then
  printf 'world size %s must be divisible by TP_SIZE=%s\n' \
    "$WORLD_SIZE" "$TP_SIZE" >&2
  exit 2
fi
DP_SIZE=$((WORLD_SIZE / TP_SIZE))
GLOBAL_BATCH=$((DP_SIZE * BATCH_SIZE * ACCUMULATION_STEPS))
if [[ -n "${EXPECTED_WORLD_SIZE:-}" ]] \
  && (( WORLD_SIZE != EXPECTED_WORLD_SIZE )); then
  printf 'world size %s != expected paper world size %s\n' \
    "$WORLD_SIZE" "$EXPECTED_WORLD_SIZE" >&2
  exit 2
fi
if [[ -n "${EXPECTED_GLOBAL_BATCH:-}" ]] \
  && (( GLOBAL_BATCH != EXPECTED_GLOBAL_BATCH )); then
  printf 'global batch %s != expected paper global batch %s\n' \
    "$GLOBAL_BATCH" "$EXPECTED_GLOBAL_BATCH" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"
resolver_args=(
  "$SCRIPT_DIR/resolve_target_snapshot.py"
  --target "$TARGET_KEY"
  --metadata-out "$TARGET_SNAPSHOT_METADATA"
)
if [[ -n "${HF_CACHE_DIR:-}" ]]; then
  resolver_args+=(--cache-dir "$HF_CACHE_DIR")
fi
TARGET_SNAPSHOT=$("$PYTHON" "${resolver_args[@]}")

printf 'Training target %s from pinned snapshot %s\n' \
  "$TARGET_KEY" "$TARGET_SNAPSHOT"
printf 'world_size=%s dp_size=%s global_batch=%s backend=%s\n' \
  "$WORLD_SIZE" "$DP_SIZE" "$GLOBAL_BATCH" "$TARGET_BACKEND"

args=(
  "$REPO_ROOT/scripts/train_dflash.py"
  --target-model-path "$TARGET_SNAPSHOT"
  --target-snapshot-metadata "$TARGET_SNAPSHOT_METADATA"
  --require-pinned-target-snapshot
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
  --tp-size "$TP_SIZE"
  --cache-dir "$CACHE_DIR"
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
  args+=(--save-interval "${SAVE_INTERVAL:-$STOP_AFTER_STEP}")
fi
if [[ -n "${DATALOADER_NUM_WORKERS:-}" ]]; then
  args+=(--dataloader-num-workers "$DATALOADER_NUM_WORKERS")
fi
if [[ -n "${BUILD_DATASET_NUM_PROC:-}" ]]; then
  args+=(--build-dataset-num-proc "$BUILD_DATASET_NUM_PROC")
fi
if [[ -n "${SGLANG_MEM_FRACTION_STATIC:-}" ]]; then
  args+=(--sglang-mem-fraction-static "$SGLANG_MEM_FRACTION_STATIC")
fi

exec "$TORCHRUN_BIN" \
  --nnodes "$NNODES" \
  --nproc_per_node "$NPROC_PER_NODE" \
  --node_rank "$NODE_RANK" \
  --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" \
  "${args[@]}"
