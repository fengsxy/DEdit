#!/usr/bin/env bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --job-name=cevis-smk
#SBATCH --output=/fsx/yuglongx/SpecForge/slurm_logs/dedit_ce_future_visibility/%x_%j.out
#SBATCH --error=/fsx/yuglongx/SpecForge/slurm_logs/dedit_ce_future_visibility/%x_%j.out

set -euo pipefail

: "${MANIFEST_KEY:?MANIFEST_KEY is required}"
: "${SUITE:?SUITE is required}"

ROOT=/fsx/yuglongx/experiments/dedit_ce_future_visibility_counterfactual_20260818_v1
OUT_ROOT=/fsx/yuglongx/SpecForge/outputs/dedit_ce_future_visibility_counterfactual_smoke_20260818_v1
OUT="$OUT_ROOT/${MANIFEST_KEY}_${SUITE}_${SLURM_JOB_ID}"
PYTHON=/fsx/yuglongx/SpecForge/.venv/bin/python
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
REQUIRE_REFERENCE_MATCH=${REQUIRE_REFERENCE_MATCH:-1}

export HF_HOME=/fsx/yuglongx/.cache/huggingface
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OUT" \
  /fsx/yuglongx/SpecForge/slurm_logs/dedit_ce_future_visibility
cd "$ROOT"

"$PYTHON" -m unittest discover -s tests -v
"$PYTHON" counterfactual_eval.py \
  --config "$ROOT/config_hyperpod.json" \
  --manifest-key "$MANIFEST_KEY" \
  --suite "$SUITE" \
  --output-dir "$OUT" \
  --max-prompts 1 \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --direct-reference \
  --validate-mask-control
VALIDATE_ARGS=()
if [[ "$REQUIRE_REFERENCE_MATCH" == "1" ]]; then
  VALIDATE_ARGS+=(--require-reference-match)
fi
"$PYTHON" validate_counterfactual.py "$OUT" "${VALIDATE_ARGS[@]}"
