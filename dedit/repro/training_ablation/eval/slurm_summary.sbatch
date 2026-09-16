#!/usr/bin/env bash
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00

set -euo pipefail

: "${BUNDLE_DIR:?}"
: "${OUTPUT_ROOT:?}"
: "${RUN_KIND:?}"

/fsx/yuglongx/SpecForge/.venv/bin/python "$BUNDLE_DIR/summarize.py" \
  --output-root "$OUTPUT_ROOT" \
  --run-kind "$RUN_KIND"
