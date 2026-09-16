#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR=${BUNDLE_DIR:-/fsx/yuglongx/experiments/m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1}
BASE_REPO=${BASE_REPO:-/fsx/yuglongx/SpecForge}
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE_REPO/outputs/m2t_t2t_gt_preserve_2x2_ce_5l_100k_smoke_20260819_v1}

test -f "$BUNDLE_DIR/SOURCE_MANIFEST.sha256"
test ! -e "$OUTPUT_ROOT"
mkdir -p "$BUNDLE_DIR/logs"

extra_args=()
if [[ -n "${NODELIST:-}" ]]; then
  extra_args+=(--nodelist="$NODELIST")
fi

sbatch \
  --parsable \
  "${extra_args[@]}" \
  --export=ALL,BUNDLE_DIR="$BUNDLE_DIR",OUTPUT_ROOT="$OUTPUT_ROOT" \
  "$BUNDLE_DIR/slurm_smoke.sbatch"
