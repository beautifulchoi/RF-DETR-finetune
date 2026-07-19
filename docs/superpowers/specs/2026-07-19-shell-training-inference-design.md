# Shell Training and Inference Wrappers

## Goal

Provide two repository-local Bash entry points that run the existing RF-DETR training and inference CLIs with editable configuration values stored inside each script.

## Design

Create `script/train.sh` and `script/inference.sh`. Each script will enable strict Bash mode, resolve the repository root from its own location, define all dataset/checkpoint/model/device/output settings near the top, set `CUDA_VISIBLE_DEVICES=0`, and invoke the corresponding Python CLI. The scripts will not parse or forward command-line arguments; users edit the variables in the script when changing a run.

Training will call `train_custom.py` with the existing one-GPU defaults: segmentation Nano, one epoch, batch size one, gradient accumulation one, zero workers, seed zero, resolution 312, CUDA device, and `outputs/custom_csv_mask` as output. Inference will load `checkpoint_best_total.pth` from that output, use `prepared_dataset` as the test-image source, use confidence 0.5, and write to `outputs/custom_csv_mask/predictions`.

## Verification

Run `bash -n` on both scripts, verify the files are executable, and inspect the expanded command paths without starting a model run. Existing Python CLIs remain the source of argument validation and runtime behavior.
