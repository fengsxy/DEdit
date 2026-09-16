#!/usr/bin/env bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=1-12:00:00

set -euo pipefail

: "${BUNDLE_DIR:?}"
: "${OUTPUT_ROOT:?}"
: "${RUN_KIND:?}"
: "${SUITE:?}"
: "${METHOD_ID:?}"

gpu_processes=$(
  nvidia-smi \
    --query-compute-apps=pid,process_name,used_memory \
    --format=csv,noheader,nounits
)
if [[ -n "$gpu_processes" ]]; then
  printf 'refusing dirty GPU node %s:\n%s\n' \
    "$(hostname)" "$gpu_processes" >&2
  exit 3
fi
printf 'clean GPU preflight: %s\n' "$(hostname)"

bash "$BUNDLE_DIR/run_suite.sh"
