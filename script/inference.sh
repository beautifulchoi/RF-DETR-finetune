#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="python3"
CHECKPOINT="$PROJECT_ROOT/outputs/custom_csv_mask/checkpoint_best_total.pth"
DATASET_DIR="$PROJECT_ROOT/prepared_dataset"
CONFIDENCE="0.5"
OUTPUT_DIR="$PROJECT_ROOT/outputs/custom_csv_mask/predictions"

export CUDA_VISIBLE_DEVICES="0"

exec "$PYTHON_BIN" "$PROJECT_ROOT/infer_custom.py" \
  --checkpoint "$CHECKPOINT" \
  --dataset-dir "$DATASET_DIR" \
  --confidence "$CONFIDENCE" \
  --output-dir "$OUTPUT_DIR"
