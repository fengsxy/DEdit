#!/usr/bin/env bash
#SBATCH --partition=dev
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --job-name=q8ce32-3k
#SBATCH --output=/fsx/yuglongx/experiments/qwen3_8b_gt_ce_w16_to_w32_3k_20260818_v1/logs/%x_%j.out
#SBATCH --error=/fsx/yuglongx/experiments/qwen3_8b_gt_ce_w16_to_w32_3k_20260818_v1/logs/%x_%j.out

set -euo pipefail

: "${OUTPUT_DIR:?set OUTPUT_DIR}"
: "${SMOKE_OUTPUT_DIR:?set SMOKE_OUTPUT_DIR}"
: "${SMOKE_LOG_PATH:?set SMOKE_LOG_PATH}"
BUNDLE_DIR=${BUNDLE_DIR:-/fsx/yuglongx/experiments/qwen3_8b_gt_ce_w16_to_w32_3k_20260818_v1}
SOURCE_DIR=${SOURCE_DIR:-/fsx/yuglongx/SpecForge_qwen3_8b_gt_ce_w32_20260818_hpd}
VENV_DIR=${VENV_DIR:-/fsx/yuglongx/SpecForge/.venv}
export BUNDLE_DIR SOURCE_DIR

assert_clean_nodes() {
  srun --nodes=2 --ntasks=2 --ntasks-per-node=1 bash -c '
    processes=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory \
      --format=csv,noheader,nounits || true)
    if [[ -n "${processes//[[:space:]]/}" ]]; then
      printf "dirty node %s:\n%s\n" "$(hostname)" "$processes" >&2
      exit 42
    fi
    printf "clean GPU preflight: %s\n" "$(hostname)"
  '
}

assert_clean_nodes

export PYTHONPATH="$SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
"$VENV_DIR/bin/python" "$BUNDLE_DIR/tests/test_sample_jsonl.py"
"$VENV_DIR/bin/python" "$BUNDLE_DIR/tests/test_l1_loss.py"
"$VENV_DIR/bin/python" "$BUNDLE_DIR/tests/test_attention_masks.py"
"$VENV_DIR/bin/python" "$BUNDLE_DIR/verify_smoke_output.py" \
  --output-dir "$SMOKE_OUTPUT_DIR" \
  --log "$SMOKE_LOG_PATH" \
  --expected-step 1

RUN_KIND=full bash "$BUNDLE_DIR/run_w32_3k.sh"

LOG_FILE=$BUNDLE_DIR/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out
"$VENV_DIR/bin/python" "$BUNDLE_DIR/verify_full_output.py" \
  --output-dir "$OUTPUT_DIR" \
  --log "$LOG_FILE" \
  --expected-step 3000
