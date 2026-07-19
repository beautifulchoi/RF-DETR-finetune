#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="python3"
DATASET_DIR="$PROJECT_ROOT/prepared_dataset"
MODEL_VARIANT="seg-nano"
EPOCHS="1"
BATCH_SIZE="1"
GRAD_ACCUM_STEPS="1"
RESOLUTION="312"
NUM_WORKERS="0"
SEED="0"
DEVICE="cuda"
OUTPUT_DIR="$PROJECT_ROOT/outputs/custom_csv_mask"

export CUDA_VISIBLE_DEVICES="0"

exec "$PYTHON_BIN" "$PROJECT_ROOT/train_custom.py" \
  --dataset-dir "$DATASET_DIR" \
  --model-variant "$MODEL_VARIANT" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum-steps "$GRAD_ACCUM_STEPS" \
  --resolution "$RESOLUTION" \
  --num-workers "$NUM_WORKERS" \
  --seed "$SEED" \
  --device "$DEVICE" \
  --output-dir "$OUTPUT_DIR"
