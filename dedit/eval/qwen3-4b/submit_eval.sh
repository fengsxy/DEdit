#!/usr/bin/env bash
set -euo pipefail

while IFS= read -r name; do
  unset "$name"
done < <(compgen -A variable SLURM_ || true)

BUNDLE_DIR=${BUNDLE_DIR:-/fsx/yuglongx/experiments/gt5_ce_w32_p1_p4_eval_20260818_v1}
OUTPUT_ROOT=${OUTPUT_ROOT:-/fsx/yuglongx/SpecForge/outputs/gt5_ce_w32_p1_p4_7suite_2048_eval_20260818_v1}
PRECOMPUTED_BASELINE_ROOT=${PRECOMPUTED_BASELINE_ROOT:-/fsx/yuglongx/SpecForge/outputs/gt5_ce_w24_checkpoint_eval_20260816_v1}
TRAIN_DEPENDENCY=${TRAIN_DEPENDENCY:-6858}
BASELINE_SPOT_CHECK_OVERRIDE=${BASELINE_SPOT_CHECK_OVERRIDE:-0.1}
PYTHON=/fsx/yuglongx/SpecForge/.venv/bin/python
SUITES=(gsm8k math500 aime25 humaneval mbpp livecodebench mt-bench)

test ! -e "$OUTPUT_ROOT"
(cd "$BUNDLE_DIR" && sha256sum -c SOURCE_MANIFEST.sha256)
(cd "$PRECOMPUTED_BASELINE_ROOT" && \
  sha256sum -c "$BUNDLE_DIR/BASELINE_MANIFEST.sha256")
mkdir -p "$OUTPUT_ROOT/logs"
"$PYTHON" "$BUNDLE_DIR/verify_setup.py" > "$OUTPUT_ROOT/static_preflight.json"
cp "$BUNDLE_DIR/README.md" "$OUTPUT_ROOT/"
cp "$BUNDLE_DIR/EXPERIMENT_RECORD.md" "$OUTPUT_ROOT/"
cp "$BUNDLE_DIR/models.json" "$OUTPUT_ROOT/"
cp "$BUNDLE_DIR/SOURCE_MANIFEST.sha256" "$OUTPUT_ROOT/"
cp "$BUNDLE_DIR/BASELINE_MANIFEST.sha256" "$OUTPUT_ROOT/"

printf '%s\n' \
  "experiment=gt5_ce_w32_p1_p4_eval" \
  "lifecycle=checkpoint_gate_submitted" \
  "submitted_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  "training_dependency=afterok:$TRAIN_DEPENDENCY" \
  "model=ce_w32" \
  "checkpoint=gt5_ce_w16_to_w32_3k_20260818_v1/epoch_0_step_3000" \
  "screen=7suite_n20_128_p1_p2_p3_p4" \
  "full=7suite_2048_p1_p2_p3_p4_symmetric_repeats" \
  "baseline_mode=frozen_shared_cache" \
  "baseline_source=$PRECOMPUTED_BASELINE_ROOT" \
  "baseline_spot_check=$BASELINE_SPOT_CHECK_OVERRIDE" \
  "p1_graph=one_pass_drafter_forward_lm_head_argmax" \
  "p2_p4_graph=all_drafter_passes_plus_token_canvas_glue" \
  "target_verifier=eager" \
  "target_revision=1cfa9a7208912126459214e8b04321603b3df60c" \
  "enable_thinking=false" \
  "temperature=0" \
  > "$OUTPUT_ROOT/launch_manifest.txt"

printf 'stage\tsuite\tjob_id\tdependency\n' \
  > "$OUTPUT_ROOT/SUBMISSION_CHAIN.tsv"

export BUNDLE_DIR OUTPUT_ROOT PRECOMPUTED_BASELINE_ROOT
export BASELINE_SPOT_CHECK_OVERRIDE
gate_id=$(sbatch --parsable \
  --dependency="afterok:$TRAIN_DEPENDENCY" \
  --job-name=ce32-eval-gate \
  --output="$OUTPUT_ROOT/logs/%x_%j.out" \
  "$BUNDLE_DIR/slurm_checkpoint_gate.sbatch")
gate_id=${gate_id%%;*}
printf 'checkpoint-gate\tall\t%s\tafterok:%s\n' \
  "$gate_id" "$TRAIN_DEPENDENCY" \
  | tee -a "$OUTPUT_ROOT/SUBMISSION_CHAIN.tsv"

screen_ids=()
for suite in "${SUITES[@]}"; do
  job_id=$(sbatch --parsable \
    --dependency="afterok:$gate_id" \
    --job-name="ce32sc-${suite}" \
    --output="$OUTPUT_ROOT/logs/%x_%j.out" \
    --export=ALL,RUN_KIND=screen,SUITE="$suite" \
    "$BUNDLE_DIR/slurm_suite.sbatch")
  job_id=${job_id%%;*}
  screen_ids+=("$job_id")
  printf 'screen\t%s\t%s\tafterok:%s\n' \
    "$suite" "$job_id" "$gate_id" \
    | tee -a "$OUTPUT_ROOT/SUBMISSION_CHAIN.tsv"
done

screen_dependency=$(IFS=:; printf '%s' "${screen_ids[*]}")
screen_summary_id=$(sbatch --parsable \
  --dependency="afterok:$screen_dependency" \
  --job-name=ce32sc-final \
  --output="$OUTPUT_ROOT/logs/%x_%j.out" \
  --export=ALL,RUN_KIND=screen \
  "$BUNDLE_DIR/slurm_summary.sbatch")
screen_summary_id=${screen_summary_id%%;*}
printf 'screen-summary\tall\t%s\tafterok:%s\n' \
  "$screen_summary_id" "$screen_dependency" \
  | tee -a "$OUTPUT_ROOT/SUBMISSION_CHAIN.tsv"

full_ids=()
for suite in "${SUITES[@]}"; do
  job_id=$(sbatch --parsable \
    --dependency="afterok:$screen_summary_id" \
    --job-name="ce32fl-${suite}" \
    --output="$OUTPUT_ROOT/logs/%x_%j.out" \
    --export=ALL,RUN_KIND=full,SUITE="$suite" \
    "$BUNDLE_DIR/slurm_suite.sbatch")
  job_id=${job_id%%;*}
  full_ids+=("$job_id")
  printf 'full\t%s\t%s\tafterok:%s\n' \
    "$suite" "$job_id" "$screen_summary_id" \
    | tee -a "$OUTPUT_ROOT/SUBMISSION_CHAIN.tsv"
done

full_dependency=$(IFS=:; printf '%s' "${full_ids[*]}")
final_summary_id=$(sbatch --parsable \
  --dependency="afterok:$full_dependency" \
  --job-name=ce32fl-final \
  --output="$OUTPUT_ROOT/logs/%x_%j.out" \
  --export=ALL,RUN_KIND=full \
  "$BUNDLE_DIR/slurm_summary.sbatch")
final_summary_id=${final_summary_id%%;*}
printf 'full-summary\tall\t%s\tafterok:%s\n' \
  "$final_summary_id" "$full_dependency" \
  | tee -a "$OUTPUT_ROOT/SUBMISSION_CHAIN.tsv"

printf '%s\n' \
  "checkpoint_gate_job=$gate_id" \
  "screen_jobs=${screen_ids[*]}" \
  "screen_summary_job=$screen_summary_id" \
  "full_jobs=${full_ids[*]}" \
  "final_summary_job=$final_summary_id" \
  "output_root=$OUTPUT_ROOT"
