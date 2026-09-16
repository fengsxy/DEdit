#!/usr/bin/env bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --job-name=cevis-full
#SBATCH --output=/fsx/yuglongx/SpecForge/slurm_logs/dedit_ce_future_visibility/%x_%j.out
#SBATCH --error=/fsx/yuglongx/SpecForge/slurm_logs/dedit_ce_future_visibility/%x_%j.out

set -euo pipefail

: "${MANIFEST_KEY:?MANIFEST_KEY is required}"
: "${SUITE:?SUITE is required}"
: "${CAMPAIGN:?CAMPAIGN is required}"
: "${MAX_NEW_TOKENS:?MAX_NEW_TOKENS is required}"

ROOT=/fsx/yuglongx/experiments/dedit_ce_future_visibility_counterfactual_20260818_v1
OUT_ROOT=/fsx/yuglongx/SpecForge/outputs/dedit_ce_future_visibility_counterfactual_20260818_v1
OUT="$OUT_ROOT/$CAMPAIGN/$SUITE"
PYTHON=/fsx/yuglongx/SpecForge/.venv/bin/python
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
MASTER_PORT=$((23000 + SLURM_JOB_ID % 20000))

export HF_HOME=/fsx/yuglongx/.cache/huggingface
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export NCCL_ASYNC_ERROR_HANDLING=1

mkdir -p "$OUT_ROOT/$CAMPAIGN" \
  /fsx/yuglongx/SpecForge/slurm_logs/dedit_ce_future_visibility
cd "$ROOT"

srun --kill-on-bad-exit=1 "$PYTHON" -m torch.distributed.run \
  --nnodes=1 \
  --nproc_per_node=8 \
  --rdzv_backend=c10d \
  --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
  "$ROOT/counterfactual_eval.py" \
  --config "$ROOT/config_hyperpod.json" \
  --manifest-key "$MANIFEST_KEY" \
  --suite "$SUITE" \
  --output-dir "$OUT" \
  --max-new-tokens "$MAX_NEW_TOKENS"

"$PYTHON" validate_counterfactual.py "$OUT"
