#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR=${BUNDLE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to a new result directory}"
: "${RUN_KIND:?set RUN_KIND to screen or full}"
: "${SUITE:?set SUITE to one of the seven bundled suites}"

PYTHON=${PYTHON:-python}
NPROC_PER_NODE=${NPROC_PER_NODE:-1}
MODEL_KEY=ce_w32

case "$RUN_KIND" in
  screen)
    MANIFEST="$BUNDLE_DIR/manifests/screen.json"
    MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}
    BASELINE_SPOT_CHECK=${BASELINE_SPOT_CHECK:-1.0}
    ;;
  full)
    MANIFEST="$BUNDLE_DIR/manifests/full.json"
    MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-2048}
    BASELINE_SPOT_CHECK=${BASELINE_SPOT_CHECK:-0.1}
    : "${SCREEN_SUMMARY:?RUN_KIND=full requires the passing seven-suite screen_summary.json}"
    if [[ ! -f "$SCREEN_SUMMARY" ]]; then
      printf 'screen summary does not exist: %s\n' "$SCREEN_SUMMARY" >&2
      exit 2
    fi
    "$PYTHON" "$BUNDLE_DIR/verify_screen_gate.py" "$SCREEN_SUMMARY"
    ;;
  *)
    printf 'unknown RUN_KIND: %s\n' "$RUN_KIND" >&2
    exit 2
    ;;
esac

if command -v sha256sum >/dev/null 2>&1; then
  (cd "$BUNDLE_DIR" && sha256sum -c SOURCE_MANIFEST.sha256)
else
  (cd "$BUNDLE_DIR" && shasum -a 256 -c SOURCE_MANIFEST.sha256)
fi
"$PYTHON" "$BUNDLE_DIR/verify_setup.py"

SUITE_DIR="$OUTPUT_ROOT/$RUN_KIND/$SUITE"
if [[ -e "$SUITE_DIR" ]]; then
  printf 'refusing to overwrite existing directory: %s\n' "$SUITE_DIR" >&2
  exit 3
fi
mkdir -p "$SUITE_DIR/comparisons" "$SUITE_DIR/$MODEL_KEY"
export TOKENIZERS_PARALLELISM=false

run_distributed() {
  local evaluator=$1
  shift
  if [[ "$NPROC_PER_NODE" -eq 1 ]]; then
    "$PYTHON" "$evaluator" "$@"
  else
    "$PYTHON" -m torch.distributed.run \
      --standalone \
      --nproc_per_node="$NPROC_PER_NODE" \
      "$evaluator" "$@"
  fi
}

BASELINE="$SUITE_DIR/baseline.jsonl"
run_distributed "$BUNDLE_DIR/unified_eval.py" baseline \
  --manifest "$MANIFEST" \
  --suite "$SUITE" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --temperature 0 \
  --expected-attn-impl sdpa \
  --out "$BASELINE"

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
  sequence=("1:a" "2:a" "3:a" "4:a" "4:b" "3:b" "2:b" "1:b")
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
