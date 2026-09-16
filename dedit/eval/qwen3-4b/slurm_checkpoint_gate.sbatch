#!/usr/bin/env bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail

: "${BUNDLE_DIR:?}"
: "${OUTPUT_ROOT:?}"
: "${PRECOMPUTED_BASELINE_ROOT:?}"

PYTHON=/fsx/yuglongx/SpecForge/.venv/bin/python
exec "$PYTHON" "$BUNDLE_DIR/verify_setup.py" \
  --deep \
  --output-root "$OUTPUT_ROOT" \
  --baseline-root "$PRECOMPUTED_BASELINE_ROOT"
