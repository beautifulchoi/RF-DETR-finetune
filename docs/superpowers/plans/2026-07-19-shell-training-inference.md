# Shell Training and Inference Wrappers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add self-contained Bash scripts for the repository's configured one-GPU training and inference runs.

**Architecture:** Each wrapper resolves the repository root, defines editable run variables, exports `CUDA_VISIBLE_DEVICES=0`, and invokes one existing Python CLI. No wrapper accepts or forwards command-line arguments.

**Tech Stack:** Bash, Python 3.10+, existing `train_custom.py` and `infer_custom.py` CLIs.

## Global Constraints

- Keep the existing RF-DETR Python entry points as the implementation of training and inference.
- Do not add dependencies or alter the Torch stack.
- Keep all run configuration variables inside the Bash scripts.
- Use exactly one visible GPU through `CUDA_VISIBLE_DEVICES=0`.

---

### Task 1: Add the training wrapper

**Files:**
- Create: `script/train.sh`

**Interfaces:**
- Consumes: `train_custom.py` and the prepared dataset at `prepared_dataset`.
- Produces: the configured RF-DETR training output under `outputs/custom_csv_mask`.

- [x] **Step 1: Add the executable wrapper**

Create `script/train.sh` with this exact behavior:

```bash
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
```

- [x] **Step 2: Verify shell syntax**

Run `bash -n script/train.sh`; expected: exit code 0.

### Task 2: Add the inference wrapper

**Files:**
- Create: `script/inference.sh`

**Interfaces:**
- Consumes: `outputs/custom_csv_mask/checkpoint_best_total.pth` and `prepared_dataset/test`.
- Produces: visualized predictions and `predictions.json` under `outputs/custom_csv_mask/predictions`.

- [x] **Step 1: Add the executable wrapper**

Create `script/inference.sh` with this exact behavior:

```bash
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
```

- [x] **Step 2: Verify shell syntax**

Run `bash -n script/inference.sh`; expected: exit code 0.

### Task 3: Set permissions and verify both wrappers

**Files:**
- Modify: `script/train.sh`
- Modify: `script/inference.sh`

- [x] **Step 1: Make both scripts executable**

Run `chmod +x script/train.sh script/inference.sh`.

- [x] **Step 2: Run the shell checks**

Run `bash -n script/train.sh && bash -n script/inference.sh` and verify `stat -c '%A'` reports executable bits for both files.

- [x] **Step 3: Commit and push**

Run:

```bash
git add script/train.sh script/inference.sh
git commit -m "feat: add train and inference shell wrappers"
git push origin rf-detr-finetune
```
