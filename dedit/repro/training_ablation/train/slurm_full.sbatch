#!/usr/bin/env bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --output=/fsx/yuglongx/experiments/m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1/logs/%x_%j.out
#SBATCH --error=/fsx/yuglongx/experiments/m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1/logs/%x_%j.out

set -euo pipefail

: "${MODE:?set MODE}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"
BUNDLE_DIR=${BUNDLE_DIR:-/fsx/yuglongx/experiments/m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1}
export BUNDLE_DIR

preexisting_gpu_processes=$(nvidia-smi \
  --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader,nounits)
if [[ -n "$preexisting_gpu_processes" ]]; then
  printf 'refusing dirty GPU allocation:\n%s\n' \
    "$preexisting_gpu_processes" >&2
  exit 4
fi

RUN_KIND=full exec bash "$BUNDLE_DIR/run_train_hyperpod.sh"
