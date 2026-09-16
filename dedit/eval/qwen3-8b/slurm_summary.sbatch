#!/usr/bin/env bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00

set -euo pipefail

: "${BUNDLE_DIR:?}"
: "${OUTPUT_ROOT:?}"
: "${RUN_KIND:?}"

PYTHON=/fsx/yuglongx/SpecForge/.venv/bin/python
"$PYTHON" "$BUNDLE_DIR/summarize.py" \
  --output-root "$OUTPUT_ROOT" \
  --run-kind "$RUN_KIND"
