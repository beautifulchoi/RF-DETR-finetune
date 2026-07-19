# RF-DETR CSV and Binary-Mask Fine-Tuning

Upstream RF-DETR revision: `f8c8d3c2ce8a043dbcad515794140b8ffff34733` (`develop`, package version `1.8.3`).

## Upstream files modified

- `src/rfdetr/training/trainer.py`: accepts the single-device list emitted by RF-DETR's own `cuda:0` resolver when checking for distributed execution. This is the smallest fix for a verified upstream crash in the configurable one-GPU path; the native trainer behavior is otherwise unchanged.

## New files added

- `tools/csv_mask_core.py`: CSV parsing, split/path checks, camera extraction, and binary-mask components/union conversion.
- `tools/csv_mask_output.py`: JSON-safe RLE serialization and deterministic image materialization.
- `tools/prepare_csv_mask_coco.py`: preparation CLI.
- `tools/coco_validation.py`: COCO, image, RLE, provenance, camera, split, and report validation.
- `tools/coco_overlay.py`: decoded-mask and bounding-box overlays.
- `tools/validate_coco_dataset.py`: validation CLI.
- `tools/create_tiny_coco.py`: small COCO-RLE smoke dataset generator.
- `tools/rfdetr_cli_common.py`: segmentation variant and supported checkpoint loading helpers.
- `tools/verify_pretrained.py`: RF-DETR cache/download behavior recorder.
- `train_custom.py`, `evaluate_custom.py`, `infer_custom.py`: native RF-DETR training, evaluation, and inference CLIs.
- `script/train.sh`, `script/inference.sh`: self-contained one-GPU training and inference wrappers with editable in-file variables.
- `tests/custom_csv_mask/test_csv_mask_pipeline.py`: synthetic adapter and validation coverage.
- `requirements.txt`: only the additional runtime dependency needed by the adapter and validator.
- `TRAINING_GUIDE.html`: offline setup and workflow guide.

## Behavior changed

- A CSV with configurable image, mask, split, and optional class columns can be converted into standard RF-DETR COCO directories.
- `val` is normalized to `valid`; CSV assignments remain authoritative and are never re-split.
- Non-zero mask pixels become foreground, with connected components as the default instance mode and union as an option.
- Empty masks are excluded by default and can be retained as negative images with `--keep-empty`.
- The converter records source paths, normalized split, camera tag, class, empty-mask state, output path, and component count in `manifest.json`.
- The validator loads every split through `pycocotools.COCO`, decodes every RLE, checks geometry and source provenance, writes a concise JSON report, and saves overlays.
- Training and evaluation use RF-DETR's native high-level API; inference loads checkpoints with `RFDETR.from_checkpoint`.
- The CLI defaults to `cuda` for one visible GPU and also supports explicit `cuda:0` after the minimal trainer compatibility fix above.
- The Bash wrappers run the existing CLIs with fixed variables inside each script and do not forward command-line arguments.

## Behavior intentionally left unchanged

- RF-DETR's native COCO dataset class, augmentations, loss, EMA, checkpointing, logging, COCO metrics, model constructors, inference post-processing, and cache/download implementation remain upstream behavior.
- No PyTorch, TorchVision, TorchAudio, CUDA, or unrelated package is listed in the project-local requirements file or upgraded by this change.

## Dependency actions

- `pycocotools` was installed in the existing Python 3.9 environment because it was missing and is required by the validator.
- The requested editable install was executed in a temporary Python 3.10 virtual environment with `--no-deps`; it succeeded without installing the PyTorch stack. Its `pip check` reports the intentionally omitted RF-DETR runtime dependencies because that isolated environment has no dependencies.
- The host Python 3.9 environment has CUDA-enabled Torch 2.8.0+cu128 and was not changed. RF-DETR 1.8.3 requires Python >=3.10 and Transformers 5.x also requires Python >=3.10, so the one-GPU acceptance run used an already-existing Python 3.10 CUDA environment with Torch 2.11.0+cu130 plus a disposable non-Torch dependency overlay. Neither installed Torch environment was modified.
- The existing environment's `pip check` was not clean before this work: `mmcv 1.3.0` reports missing `addict` and `yapf`. Those unrelated packages were not changed.
- The one-GPU acceptance run completed with `CUDA_VISIBLE_DEVICES=0`, trained `seg-nano` for exactly one epoch, created checkpoints, evaluated the test split with box and mask metrics, reloaded a checkpoint in fresh processes, and saved an inference visualization plus `predictions.json`.
