#!/usr/bin/env bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=cevis-final
#SBATCH --output=/fsx/yuglongx/SpecForge/slurm_logs/dedit_ce_future_visibility/%x_%j.out
#SBATCH --error=/fsx/yuglongx/SpecForge/slurm_logs/dedit_ce_future_visibility/%x_%j.out

set -euo pipefail

ROOT=/fsx/yuglongx/experiments/dedit_ce_future_visibility_counterfactual_20260818_v1
OUT_ROOT=/fsx/yuglongx/SpecForge/outputs/dedit_ce_future_visibility_counterfactual_20260818_v1
ANALYSIS="$OUT_ROOT/analysis"
PYTHON=/fsx/yuglongx/SpecForge/.venv/bin/python
TARGET=/fsx/yuglongx/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c

export HF_HOME=/fsx/yuglongx/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$ANALYSIS"
cd "$ROOT"

"$PYTHON" summarize_counterfactual.py \
  --output-root "$OUT_ROOT" \
  --target "$TARGET" \
  --out-dir "$ANALYSIS"
"$PYTHON" extract_counterfactual_examples.py \
  --output-root "$OUT_ROOT" \
  --target "$TARGET" \
  --out-dir "$ANALYSIS"
