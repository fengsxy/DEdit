#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR=${BUNDLE_DIR:-/fsx/yuglongx/experiments/m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1}
BASE_REPO=${BASE_REPO:-/fsx/yuglongx/SpecForge}
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE_REPO/outputs/m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1}
SMOKE_ROOT=${SMOKE_ROOT:-$BASE_REPO/outputs/m2t_t2t_gt_preserve_2x2_ce_5l_100k_smoke_20260819_v1}
JOB_RECORD=$OUTPUT_ROOT/FULL_JOBS.tsv

test -f "$SMOKE_ROOT/SMOKE_VERIFIED.json"
mkdir -p "$BUNDLE_DIR/logs"
mkdir -p "$OUTPUT_ROOT"
test ! -e "$JOB_RECORD"

for mode in t2t_only joint_fixed gt_t2t_only gt_joint_fixed; do
  short=${mode//_/}
  job_id=$(sbatch \
    --parsable \
    --job-name="m2t2t-5lce-${short:0:7}" \
    --export=ALL,BUNDLE_DIR="$BUNDLE_DIR",MODE="$mode",OUTPUT_DIR="$OUTPUT_ROOT/$mode" \
    "$BUNDLE_DIR/slurm_full.sbatch")
  printf '%s\t%s\n' "$mode" "$job_id" | tee -a "$JOB_RECORD"
done
