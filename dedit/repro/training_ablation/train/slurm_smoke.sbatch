#!/usr/bin/env bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --job-name=m2t2t-5lce-smk
#SBATCH --output=/fsx/yuglongx/experiments/m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1/logs/%x_%j.out
#SBATCH --error=/fsx/yuglongx/experiments/m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1/logs/%x_%j.out

set -euo pipefail

BUNDLE_DIR=${BUNDLE_DIR:-/fsx/yuglongx/experiments/m2t_t2t_gt_preserve_2x2_ce_5l_100k_20260819_v1}
BASE_REPO=${BASE_REPO:-/fsx/yuglongx/SpecForge}
OUTPUT_ROOT=${OUTPUT_ROOT:-$BASE_REPO/outputs/m2t_t2t_gt_preserve_2x2_ce_5l_100k_smoke_20260819_v1}
VENV_DIR=${VENV_DIR:-$BASE_REPO/.venv}
export BUNDLE_DIR BASE_REPO

preexisting_gpu_processes=$(nvidia-smi \
  --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader,nounits)
if [[ -n "$preexisting_gpu_processes" ]]; then
  printf 'refusing dirty GPU allocation:\n%s\n' \
    "$preexisting_gpu_processes" >&2
  exit 4
fi

(cd "$BUNDLE_DIR" && sha256sum -c SOURCE_MANIFEST.sha256)
"$VENV_DIR/bin/python" "$BUNDLE_DIR/tests/test_ce_2x2.py"

for mode in t2t_only joint_fixed gt_t2t_only gt_joint_fixed; do
  MODE=$mode \
  OUTPUT_DIR="$OUTPUT_ROOT/$mode" \
  RUN_KIND=smoke \
  bash "$BUNDLE_DIR/run_train_hyperpod.sh"
  test -f "$OUTPUT_ROOT/$mode/epoch_1_step_2/model.safetensors"
  test -s "$OUTPUT_ROOT/$mode/trajectory.jsonl"
done

"$VENV_DIR/bin/python" "$BUNDLE_DIR/verify_trajectory_parity.py" \
  --t2t-only "$OUTPUT_ROOT/t2t_only/trajectory.jsonl" \
  --joint-fixed "$OUTPUT_ROOT/joint_fixed/trajectory.jsonl" \
  --gt-t2t-only "$OUTPUT_ROOT/gt_t2t_only/trajectory.jsonl" \
  --gt-joint-fixed "$OUTPUT_ROOT/gt_joint_fixed/trajectory.jsonl" \
  --expected-steps 1,2 \
  | tee "$OUTPUT_ROOT/SMOKE_VERIFIED.json"

"$VENV_DIR/bin/python" - "$OUTPUT_ROOT/gt_joint_fixed/trajectory.jsonl" <<'PY'
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
assert [row["global_step"] for row in rows] == [1, 2]
for row in rows:
    assert row["mode"] == "gt_joint_fixed"
    assert 0 < row["train/gt_fill_rate"] <= 1
    assert 0 <= row["train/gt_overwrite_rate"] <= row["train/gt_fill_rate"]
print("verified: gt_joint_fixed trajectory is plot-compatible")
PY
