#!/usr/bin/env bash
set -euo pipefail

ROOT=/fsx/yuglongx/experiments/dedit_ce_future_visibility_counterfactual_20260818_v1

printf 'manifest_key\tsuite\tjob_id\n'
for spec in \
  "general:gsm8k:64:1" \
  "reasoning_summary:structured_reasoning_summary:128:0" \
  "explicit_patch:explicit_patch:128:1"; do
  IFS=: read -r manifest_key suite max_new_tokens require_reference <<<"$spec"
  job_id=$(
    sbatch --parsable \
      --job-name="cevis-${suite}" \
      --export=ALL,MANIFEST_KEY="$manifest_key",SUITE="$suite",MAX_NEW_TOKENS="$max_new_tokens",REQUIRE_REFERENCE_MATCH="$require_reference" \
      "$ROOT/slurm_smoke.sbatch"
  )
  printf '%s\t%s\t%s\n' "$manifest_key" "$suite" "$job_id"
done
