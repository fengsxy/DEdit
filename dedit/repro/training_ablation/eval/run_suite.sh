#!/usr/bin/env bash
set -euo pipefail

: "${BUNDLE_DIR:?}"
: "${OUTPUT_ROOT:?}"
: "${RUN_KIND:?set RUN_KIND to smoke or full}"
: "${SUITE:?}"
: "${METHOD_ID:?}"

PYTHON=/fsx/yuglongx/SpecForge/.venv/bin/python
BASELINE_ROOT=/fsx/yuglongx/SpecForge/outputs/gt_preserve_3l_probability_l1_800k_full_cg_20260815_v1/full

case "$METHOD_ID" in
  m2ce_full|m2ce_minus_joint|m2ce_minus_gt|m2ce_minus_both)
    ;;
  *)
    printf 'unknown METHOD_ID: %s\n' "$METHOD_ID" >&2
    exit 2
    ;;
esac

case "$RUN_KIND" in
  smoke)
    test "$SUITE" = gsm8k
    MANIFEST="$BUNDLE_DIR/manifests/smoke.json"
    MAX_NEW_TOKENS=128
    SUITE_DIR="$OUTPUT_ROOT/smoke/$SUITE/$METHOD_ID"
    ;;
  full)
    MANIFEST="$BUNDLE_DIR/manifests/full.json"
    MAX_NEW_TOKENS=2048
    SUITE_DIR="$OUTPUT_ROOT/full/$SUITE"
    ;;
  *)
    printf 'unknown RUN_KIND: %s\n' "$RUN_KIND" >&2
    exit 2
    ;;
esac

(
  cd "$BUNDLE_DIR"
  sha256sum -c SOURCE_MANIFEST.sha256
)

EDITOR_HASH_RECORD="$OUTPUT_ROOT/integrity/${METHOD_ID}_editor.json"
VERIFY_ARGS=(
  --method "$METHOD_ID"
  --run-kind "$RUN_KIND"
  --suite "$SUITE"
  --editor-hash-record "$EDITOR_HASH_RECORD"
)
if [[ "$RUN_KIND" == smoke ]]; then
  VERIFY_ARGS+=(--freeze-editor-hash)
else
  "$PYTHON" "$BUNDLE_DIR/method_smoke_gate.py" verify \
    --method "$METHOD_ID" \
    --gate "$OUTPUT_ROOT/smoke_gates/${METHOD_ID}.json"
fi
"$PYTHON" "$BUNDLE_DIR/verify_setup.py" "${VERIFY_ARGS[@]}"

export UE_METHODS="$BUNDLE_DIR/methods.json"
export HF_HOME=/fsx/yuglongx/.cache/huggingface
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

mkdir -p "$SUITE_DIR"
launch_index=0

run_distributed() {
  launch_index=$((launch_index + 1))
  export MASTER_PORT=$((20000 + SLURM_JOB_ID % 7000 + launch_index))
  srun --kill-on-bad-exit=1 "$PYTHON" -m torch.distributed.run \
    --nnodes=1 \
    --nproc_per_node=8 \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    "$BUNDLE_DIR/unified_eval.py" "$@"
}

run_cell() {
  local label=$1
  local baseline=$2
  local spot_check=$3
  local graph=$4
  local output="$SUITE_DIR/${label}.jsonl"
  local summary="${output%.jsonl}.summary.json"
  local graph_args=()
  if [[ "$graph" == true ]]; then
    graph_args=(--cross-pair-full-graph)
  fi

  if [[ -f "$summary" ]]; then
    "$PYTHON" "$BUNDLE_DIR/verify_cell.py" \
      --manifest "$MANIFEST" \
      --methods "$BUNDLE_DIR/methods.json" \
      --output "$output" \
      --suite "$SUITE" \
      --model "$METHOD_ID" \
      --graph "$graph"
    printf 'skip validated cell %s/%s/%s\n' \
      "$METHOD_ID" "$SUITE" "$label"
    return
  fi
  test ! -e "$output"

  run_distributed run \
    --manifest "$MANIFEST" \
    --suite "$SUITE" \
    --model "$METHOD_ID" \
    --decode-mode pass2 \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    "${graph_args[@]}" \
    --baseline-from "$baseline" \
    --baseline-spot-check "$spot_check" \
    --out "$output"
  "$PYTHON" "$BUNDLE_DIR/verify_cell.py" \
    --manifest "$MANIFEST" \
    --methods "$BUNDLE_DIR/methods.json" \
    --output "$output" \
    --suite "$SUITE" \
    --model "$METHOD_ID" \
    --graph "$graph"
}

if [[ "$RUN_KIND" == smoke ]]; then
  BASELINE="$SUITE_DIR/baseline.jsonl"
  if [[ ! -f "$BASELINE" ]]; then
    run_distributed baseline \
      --manifest "$MANIFEST" \
      --suite "$SUITE" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --out "$BASELINE"
  fi

  run_cell "${METHOD_ID}_graph" "$BASELINE" 1.0 true
  run_cell "${METHOD_ID}_eager" "$BASELINE" 1.0 false
  "$PYTHON" "$BUNDLE_DIR/compare_cells.py" \
    --reference "$SUITE_DIR/${METHOD_ID}_eager.jsonl" \
    --candidate "$SUITE_DIR/${METHOD_ID}_graph.jsonl" \
    --out "$SUITE_DIR/graph_vs_eager.json" \
    --suite "$SUITE" \
    --require-output-match
  "$PYTHON" "$BUNDLE_DIR/method_smoke_gate.py" finalize \
    --method "$METHOD_ID" \
    --branch "$SUITE_DIR" \
    --editor-hash-record "$EDITOR_HASH_RECORD" \
    --out "$OUTPUT_ROOT/smoke_gates/${METHOD_ID}.json"
  exit 0
fi

BASELINE="$BASELINE_ROOT/$SUITE/baseline.jsonl"
test -f "$BASELINE"
run_cell "${METHOD_ID}_a" "$BASELINE" 0.1 true
run_cell "${METHOD_ID}_b" "$BASELINE" 0.0 true

"$PYTHON" "$BUNDLE_DIR/compare_cells.py" \
  --reference "$SUITE_DIR/${METHOD_ID}_a.jsonl" \
  --candidate "$SUITE_DIR/${METHOD_ID}_b.jsonl" \
  --out "$SUITE_DIR/${METHOD_ID}_b_vs_a.json" \
  --suite "$SUITE" \
  --require-output-match
