#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR=${BUNDLE_DIR:-/fsx/yuglongx/experiments/m2t_t2t_gt_preserve_2x2_ce_5l_full_eval_20260819_v1}
OUTPUT_ROOT=${OUTPUT_ROOT:-/fsx/yuglongx/SpecForge/outputs/m2t_t2t_gt_preserve_2x2_ce_5l_full_eval_20260819_v1}
SUITES=(gsm8k math500 aime25 humaneval mbpp livecodebench mt-bench)
METHODS=(
  m2ce_full
  m2ce_minus_joint
  m2ce_minus_gt
  m2ce_minus_both
)
declare -A TRAIN_JOBS=(
  [m2ce_full]=7302
  [m2ce_minus_joint]=7301
  [m2ce_minus_gt]=7300
  [m2ce_minus_both]=7299
)
declare -A TAGS=(
  [m2ce_full]=full
  [m2ce_minus_joint]=mj
  [m2ce_minus_gt]=mgt
  [m2ce_minus_both]=mb
)
declare -A SMOKE_JOBS
declare -A SUITE_JOBS
declare -A RECONCILE_JOBS
RECORD="$OUTPUT_ROOT/SUBMISSION.tsv"

(
  cd "$BUNDLE_DIR"
  sha256sum -c SOURCE_MANIFEST.sha256
)
test -f "$BUNDLE_DIR/manifests/full.json"
test -f "$BUNDLE_DIR/manifests/smoke.json"
test -f "$BUNDLE_DIR/methods.json"
test ! -e "$RECORD"
test ! -e "$OUTPUT_ROOT/smoke"
test ! -e "$OUTPUT_ROOT/full"
mkdir -p \
  "$OUTPUT_ROOT/logs" \
  "$OUTPUT_ROOT/integrity" \
  "$OUTPUT_ROOT/smoke_gates"
printf 'stage\tmethod\tsuite\ttrain_job\tdependency\tjob_id\n' > "$RECORD"

job_state() {
  local job_id=$1
  sacct -n -X -j "$job_id" --format=State |
    awk 'NF {sub(/[+].*/, "", $1); print $1; exit}'
}

for method in "${METHODS[@]}"; do
  train_job=${TRAIN_JOBS[$method]}
  state=$(job_state "$train_job")
  dependency_args=()
  dependency=none
  case "$state" in
    COMPLETED)
      ;;
    RUNNING|PENDING|CONFIGURING|COMPLETING|SUSPENDED)
      dependency="afterok:$train_job"
      dependency_args=(--dependency="$dependency")
      ;;
    *)
      printf 'training job %s for %s is not launchable: %s\n' \
        "$train_job" "$method" "$state" >&2
      exit 3
      ;;
  esac

  tag=${TAGS[$method]}
  smoke_id=$(sbatch --parsable \
    "${dependency_args[@]}" \
    --job-name="m25-sm-$tag" \
    --output="$OUTPUT_ROOT/logs/%x_%j.out" \
    --export=ALL,BUNDLE_DIR="$BUNDLE_DIR",OUTPUT_ROOT="$OUTPUT_ROOT",RUN_KIND=smoke,SUITE=gsm8k,METHOD_ID="$method" \
    "$BUNDLE_DIR/slurm_suite.sbatch")
  SMOKE_JOBS[$method]=$smoke_id
  printf 'smoke\t%s\tgsm8k\t%s\t%s\t%s\n' \
    "$method" "$train_job" "$dependency" "$smoke_id" | tee -a "$RECORD"

  for suite in "${SUITES[@]}"; do
    suite_id=$(sbatch --parsable \
      --dependency="afterok:$smoke_id" \
      --job-name="m25-$tag-$suite" \
      --output="$OUTPUT_ROOT/logs/%x_%j.out" \
      --export=ALL,BUNDLE_DIR="$BUNDLE_DIR",OUTPUT_ROOT="$OUTPUT_ROOT",RUN_KIND=full,SUITE="$suite",METHOD_ID="$method" \
      "$BUNDLE_DIR/slurm_suite.sbatch")
    SUITE_JOBS["$method|$suite"]=$suite_id
    printf 'suite\t%s\t%s\t%s\tafterok:%s\t%s\n' \
      "$method" "$suite" "$train_job" "$smoke_id" "$suite_id" |
      tee -a "$RECORD"
  done
done

smoke_dependencies=$(
  IFS=:
  printf '%s' \
    "${SMOKE_JOBS[m2ce_full]}" \
    ":${SMOKE_JOBS[m2ce_minus_joint]}" \
    ":${SMOKE_JOBS[m2ce_minus_gt]}" \
    ":${SMOKE_JOBS[m2ce_minus_both]}"
)
smoke_summary_id=$(sbatch --parsable \
  --dependency="afterok:$smoke_dependencies" \
  --job-name=m25-smoke-summary \
  --output="$OUTPUT_ROOT/logs/%x_%j.out" \
  --export=ALL,BUNDLE_DIR="$BUNDLE_DIR",OUTPUT_ROOT="$OUTPUT_ROOT",RUN_KIND=smoke \
  "$BUNDLE_DIR/slurm_summary.sbatch")
printf 'smoke-summary\tall\tall\t-\tafterok:%s\t%s\n' \
  "$smoke_dependencies" "$smoke_summary_id" | tee -a "$RECORD"

for suite in "${SUITES[@]}"; do
  suite_dependencies=$(
    IFS=:
    printf '%s' \
      "${SUITE_JOBS["m2ce_full|$suite"]}" \
      ":${SUITE_JOBS["m2ce_minus_joint|$suite"]}" \
      ":${SUITE_JOBS["m2ce_minus_gt|$suite"]}" \
      ":${SUITE_JOBS["m2ce_minus_both|$suite"]}"
  )
  reconcile_id=$(sbatch --parsable \
    --dependency="afterok:$suite_dependencies" \
    --job-name="m25-rec-$suite" \
    --output="$OUTPUT_ROOT/logs/%x_%j.out" \
    --export=ALL,BUNDLE_DIR="$BUNDLE_DIR",OUTPUT_ROOT="$OUTPUT_ROOT",SUITE="$suite" \
    "$BUNDLE_DIR/slurm_reconcile.sbatch")
  RECONCILE_JOBS[$suite]=$reconcile_id
  printf 'reconcile\tall\t%s\t-\tafterok:%s\t%s\n' \
    "$suite" "$suite_dependencies" "$reconcile_id" | tee -a "$RECORD"
done

final_dependencies=$(
  IFS=:
  printf '%s' \
    "${RECONCILE_JOBS[gsm8k]}" \
    ":${RECONCILE_JOBS[math500]}" \
    ":${RECONCILE_JOBS[aime25]}" \
    ":${RECONCILE_JOBS[humaneval]}" \
    ":${RECONCILE_JOBS[mbpp]}" \
    ":${RECONCILE_JOBS[livecodebench]}" \
    ":${RECONCILE_JOBS[mt-bench]}"
)
summary_id=$(sbatch --parsable \
  --dependency="afterok:$final_dependencies" \
  --job-name=m25-final \
  --output="$OUTPUT_ROOT/logs/%x_%j.out" \
  --export=ALL,BUNDLE_DIR="$BUNDLE_DIR",OUTPUT_ROOT="$OUTPUT_ROOT",RUN_KIND=full \
  "$BUNDLE_DIR/slurm_summary.sbatch")
printf 'summary\tall\tall\t-\tafterok:%s\t%s\n' \
  "$final_dependencies" "$summary_id" | tee -a "$RECORD"
