#!/usr/bin/env bash
set -euo pipefail

while IFS= read -r name; do
  unset "$name"
done < <(compgen -A variable SLURM_ || true)

BUNDLE_DIR=${BUNDLE_DIR:-/fsx/yuglongx/experiments/qwen3_8b_gt_ce_w16_to_w32_3k_20260818_v1}
SMOKE_OUTPUT_DIR=${SMOKE_OUTPUT_DIR:-/fsx/yuglongx/SpecForge/outputs/qwen3_8b_gt_ce_w16_to_w32_3k_smoke_20260818_v1}
FULL_OUTPUT_DIR=${FULL_OUTPUT_DIR:-/fsx/yuglongx/SpecForge/outputs/qwen3_8b_gt_ce_w16_to_w32_3k_20260818_v1}
NODELIST=${NODELIST:-}

node_args=()
if [[ -n "$NODELIST" ]]; then
  node_args+=(--nodelist="$NODELIST")
fi

mkdir -p "$BUNDLE_DIR/logs"
test ! -e "$SMOKE_OUTPUT_DIR"
test ! -e "$FULL_OUTPUT_DIR"

SMOKE_JOB_ID=$(sbatch --parsable \
  "${node_args[@]}" \
  --export=ALL,BUNDLE_DIR="$BUNDLE_DIR",OUTPUT_DIR="$SMOKE_OUTPUT_DIR" \
  "$BUNDLE_DIR/slurm_smoke.sbatch")
SMOKE_LOG_PATH=$BUNDLE_DIR/logs/q8ce32-smk_${SMOKE_JOB_ID}.out

FULL_JOB_ID=$(sbatch --parsable \
  "${node_args[@]}" \
  --dependency=afterok:"$SMOKE_JOB_ID" \
  --export=ALL,BUNDLE_DIR="$BUNDLE_DIR",OUTPUT_DIR="$FULL_OUTPUT_DIR",SMOKE_OUTPUT_DIR="$SMOKE_OUTPUT_DIR",SMOKE_LOG_PATH="$SMOKE_LOG_PATH" \
  "$BUNDLE_DIR/slurm_full.sbatch")

cat > "$BUNDLE_DIR/submission.env" <<EOF
SMOKE_JOB_ID=$SMOKE_JOB_ID
FULL_JOB_ID=$FULL_JOB_ID
SMOKE_OUTPUT_DIR=$SMOKE_OUTPUT_DIR
FULL_OUTPUT_DIR=$FULL_OUTPUT_DIR
NODELIST=$NODELIST
EOF

printf 'smoke_job_id=%s\n' "$SMOKE_JOB_ID"
printf 'full_job_id=%s\n' "$FULL_JOB_ID"
printf 'smoke_output=%s\n' "$SMOKE_OUTPUT_DIR"
printf 'full_output=%s\n' "$FULL_OUTPUT_DIR"
