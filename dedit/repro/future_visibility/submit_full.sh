#!/usr/bin/env bash
set -euo pipefail

ROOT=/fsx/yuglongx/experiments/dedit_ce_future_visibility_counterfactual_20260818_v1
SUITES=(gsm8k math500 aime25 humaneval mbpp livecodebench mt-bench)
JOB_IDS=()

printf 'campaign\tmanifest_key\tsuite\tjob_id\n'
for suite in "${SUITES[@]}"; do
  job_id=$(
    sbatch --parsable \
      --job-name="cevis-${suite}" \
      --export=ALL,MANIFEST_KEY=general,SUITE="$suite",CAMPAIGN=general_full,MAX_NEW_TOKENS=2048 \
      "$ROOT/slurm_full.sbatch"
  )
  JOB_IDS+=("$job_id")
  printf 'general_full\tgeneral\t%s\t%s\n' "$suite" "$job_id"
done

job_id=$(
  sbatch --parsable \
    --job-name=cevis-reason \
    --export=ALL,MANIFEST_KEY=reasoning_summary,SUITE=structured_reasoning_summary,CAMPAIGN=reasoning_summary_n1000,MAX_NEW_TOKENS=768 \
    "$ROOT/slurm_full.sbatch"
)
JOB_IDS+=("$job_id")
printf 'reasoning_summary_n1000\treasoning_summary\tstructured_reasoning_summary\t%s\n' "$job_id"

job_id=$(
  sbatch --parsable \
    --job-name=cevis-patch \
    --export=ALL,MANIFEST_KEY=explicit_patch,SUITE=explicit_patch,CAMPAIGN=explicit_patch_n1000,MAX_NEW_TOKENS=256 \
    "$ROOT/slurm_full.sbatch"
)
JOB_IDS+=("$job_id")
printf 'explicit_patch_n1000\texplicit_patch\texplicit_patch\t%s\n' "$job_id"

dependency=$(IFS=:; printf '%s' "${JOB_IDS[*]}")
finalizer_id=$(
  sbatch --parsable \
    --dependency="afterok:$dependency" \
    "$ROOT/slurm_finalize.sbatch"
)
printf 'analysis\tall\tall\t%s\n' "$finalizer_id"
