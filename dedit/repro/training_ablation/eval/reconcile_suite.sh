#!/usr/bin/env bash
set -euo pipefail

: "${BUNDLE_DIR:?}"
: "${OUTPUT_ROOT:?}"
: "${SUITE:?}"

PYTHON=/fsx/yuglongx/SpecForge/.venv/bin/python
MANIFEST="$BUNDLE_DIR/manifests/full.json"
SUITE_DIR="$OUTPUT_ROOT/full/$SUITE"
METHODS=(
  m2ce_full
  m2ce_minus_joint
  m2ce_minus_gt
  m2ce_minus_both
)

(
  cd "$BUNDLE_DIR"
  sha256sum -c SOURCE_MANIFEST.sha256
)

for model in "${METHODS[@]}"; do
  "$PYTHON" "$BUNDLE_DIR/method_smoke_gate.py" verify \
    --method "$model" \
    --gate "$OUTPUT_ROOT/smoke_gates/${model}.json"

  for replicate in a b; do
    "$PYTHON" "$BUNDLE_DIR/verify_cell.py" \
      --manifest "$MANIFEST" \
      --methods "$BUNDLE_DIR/methods.json" \
      --output "$SUITE_DIR/${model}_${replicate}.jsonl" \
      --suite "$SUITE" \
      --model "$model" \
      --graph true
  done

  "$PYTHON" "$BUNDLE_DIR/compare_cells.py" \
    --reference "$SUITE_DIR/${model}_a.jsonl" \
    --candidate "$SUITE_DIR/${model}_b.jsonl" \
    --out "$SUITE_DIR/${model}_b_vs_a.json" \
    --suite "$SUITE" \
    --require-output-match
done

for replicate in a b; do
  for model in "${METHODS[@]}"; do
    "$PYTHON" "$BUNDLE_DIR/compare_cells.py" \
      --reference "$SUITE_DIR/m2ce_full_${replicate}.jsonl" \
      --candidate "$SUITE_DIR/${model}_${replicate}.jsonl" \
      --out "$SUITE_DIR/${model}_vs_full_${replicate}.json" \
      --suite "$SUITE" \
      --require-output-match
  done
done

printf 'reconciled 5L %s with target-output parity\n' "$SUITE"
