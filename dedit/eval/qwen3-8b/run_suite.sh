#!/usr/bin/env bash
set -euo pipefail

: "${BUNDLE_DIR:?}"
: "${OUTPUT_ROOT:?}"
: "${RUN_KIND:?set RUN_KIND to screen or full}"
: "${SUITE:?}"

PYTHON=/fsx/yuglongx/SpecForge/.venv/bin/python
MODEL_KEY=ce_w32

case "$RUN_KIND" in
  screen)
    MANIFEST="$BUNDLE_DIR/manifests/screen.json"
    MAX_NEW_TOKENS=128
    BASELINE_SPOT_CHECK=1.0
    ;;
  full)
    MANIFEST="$BUNDLE_DIR/manifests/full.json"
    MAX_NEW_TOKENS=2048
    BASELINE_SPOT_CHECK=0.0
    "$PYTHON" "$BUNDLE_DIR/verify_screen_gate.py" \
      "$OUTPUT_ROOT/screen_summary.json"
    ;;
  *)
    printf 'unknown RUN_KIND: %s\n' "$RUN_KIND" >&2
    exit 2
    ;;
esac

(cd "$BUNDLE_DIR" && sha256sum -c SOURCE_MANIFEST.sha256)
"$PYTHON" "$BUNDLE_DIR/verify_setup.py" \
  --runtime \
  --output-root "$OUTPUT_ROOT" \
  --run-kind "$RUN_KIND" \
  --suite "$SUITE"

GPU_APPS=$(nvidia-smi \
  --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader,nounits || true)
if [[ -n "$GPU_APPS" ]]; then
  printf 'allocated node already has GPU compute processes:\n%s\n' \
    "$GPU_APPS" >&2
  exit 3
fi

SUITE_DIR="$OUTPUT_ROOT/$RUN_KIND/$SUITE"
test ! -e "$SUITE_DIR"
mkdir -p "$SUITE_DIR/comparisons" "$SUITE_DIR/$MODEL_KEY"

export HF_HOME=/fsx/yuglongx/.cache/huggingface
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
PORT_INDEX=0

run_distributed() {
  local evaluator=$1
  shift
  PORT_INDEX=$((PORT_INDEX + 1))
  export MASTER_PORT=$((22000 + SLURM_JOB_ID % 6000 + PORT_INDEX))
  srun --nodes=1 --ntasks=1 --kill-on-bad-exit=1 \
    "$PYTHON" -m torch.distributed.run \
    --nnodes=1 \
    --nproc_per_node=8 \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    "$evaluator" "$@"
}

BASELINE="$SUITE_DIR/baseline.jsonl"
run_distributed "$BUNDLE_DIR/unified_eval.py" baseline \
  --manifest "$MANIFEST" \
  --suite "$SUITE" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --temperature 0 \
  --expected-attn-impl sdpa \
  --out "$BASELINE"

if [[ "$RUN_KIND" == "full" ]]; then
  FROZEN_BASELINE=$(
    "$PYTHON" -c \
      'import json,sys; print(json.load(open(sys.argv[1]))["suites"][sys.argv[2]]["path"])' \
      "$BUNDLE_DIR/baseline_sources.json" "$SUITE"
  )
  "$PYTHON" "$BUNDLE_DIR/verify_baseline_identity.py" \
    --candidate "$BASELINE" \
    --reference "$FROZEN_BASELINE" \
    --suite "$SUITE"
fi

run_cell() {
  local passes=$1
  local replicate=${2:-}
  local suffix=
  if [[ -n "$replicate" ]]; then
    suffix="_$replicate"
  fi
  local mode="pass${passes}"
  local output="$SUITE_DIR/$MODEL_KEY/${mode}${suffix}.jsonl"
  local graph_args=()
  if [[ "$passes" -eq 1 ]]; then
    graph_args+=(--pass1-cuda-graph)
  else
    graph_args+=(--gtp-cuda-graph)
  fi
  export EVAL_MODEL_KEY="$MODEL_KEY"
  run_distributed "$BUNDLE_DIR/w32_unified_eval.py" run \
    --manifest "$MANIFEST" \
    --suite "$SUITE" \
    --model "$MODEL_KEY" \
    --decode-mode "$mode" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --temperature 0 \
    --expected-attn-impl sdpa \
    "${graph_args[@]}" \
    --baseline-from "$BASELINE" \
    --baseline-spot-check "$BASELINE_SPOT_CHECK" \
    --out "$output"
  "$PYTHON" "$BUNDLE_DIR/verify_cell.py" \
    --manifest "$MANIFEST" \
    --output "$output" \
    --suite "$SUITE" \
    --model "$MODEL_KEY" \
    --decode-mode "$mode"
}

compare() {
  local reference=$1
  local candidate=$2
  local output=$3
  "$PYTHON" "$BUNDLE_DIR/compare_cells.py" \
    --reference "$reference" \
    --candidate "$candidate" \
    --out "$output" \
    --suite "$SUITE" \
    --require-output-match
}

if [[ "$RUN_KIND" == "screen" ]]; then
  for passes in 1 2 3 4; do
    run_cell "$passes"
  done
  for pair in "1:2" "2:3" "3:4"; do
    IFS=: read -r reference candidate <<< "$pair"
    compare \
      "$SUITE_DIR/$MODEL_KEY/pass${reference}.jsonl" \
      "$SUITE_DIR/$MODEL_KEY/pass${candidate}.jsonl" \
      "$SUITE_DIR/comparisons/pass${candidate}_vs_pass${reference}.json"
  done
else
  sequence=(
    "1:a"
    "2:a"
    "3:a"
    "4:a"
    "4:b"
    "3:b"
    "2:b"
    "1:b"
  )
  for cell in "${sequence[@]}"; do
    IFS=: read -r passes replicate <<< "$cell"
    run_cell "$passes" "$replicate"
  done
  for passes in 1 2 3 4; do
    compare \
      "$SUITE_DIR/$MODEL_KEY/pass${passes}_a.jsonl" \
      "$SUITE_DIR/$MODEL_KEY/pass${passes}_b.jsonl" \
      "$SUITE_DIR/comparisons/pass${passes}_b_vs_a.json"
  done
  for replicate in a b; do
    for pair in "1:2" "2:3" "3:4"; do
      IFS=: read -r reference candidate <<< "$pair"
      compare \
        "$SUITE_DIR/$MODEL_KEY/pass${reference}_${replicate}.jsonl" \
        "$SUITE_DIR/$MODEL_KEY/pass${candidate}_${replicate}.jsonl" \
        "$SUITE_DIR/comparisons/pass${candidate}_vs_pass${reference}_${replicate}.json"
    done
  done
fi
