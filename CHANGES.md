# RF-DETR CSV and Binary-Mask Fine-Tuning

Upstream RF-DETR revision: `f8c8d3c2ce8a043dbcad515794140b8ffff34733` (`develop`, package version `1.8.3`).

## Upstream files modified

None. The native RF-DETR COCO loader, training loop, inference path, evaluation callbacks, checkpoint loader, and weight cache are unchanged.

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

## Behavior intentionally left unchanged

- RF-DETR's native COCO dataset class, augmentations, loss, EMA, checkpointing, logging, COCO metrics, model constructors, inference post-processing, and cache/download implementation remain upstream behavior.
- No PyTorch, TorchVision, TorchAudio, CUDA, or unrelated package is listed in the project-local requirements file or upgraded by this change.

## Dependency actions

- `pycocotools` was installed in the existing Python 3.9 environment because it was missing and is required by the validator.
- The requested editable install was executed in a temporary Python 3.10 virtual environment with `--no-deps`; it succeeded without installing the PyTorch stack. Its `pip check` reports the intentionally omitted RF-DETR runtime dependencies because that isolated environment has no dependencies.
- The existing environment's `pip check` was not clean before this work: `mmcv 1.3.0` reports missing `addict` and `yapf`. Those unrelated packages were not changed.
- The active environment is Python 3.9.5 with CPU-only Torch 2.8.0 and TorchVision 0.23.0, while RF-DETR 1.8.3 requires Python >=3.10 and the acceptance command requires one visible CUDA GPU. The adapter and validator were smoke-tested on the available Python 3.9 environment; the RF-DETR one-epoch GPU acceptance run remains blocked by this runtime mismatch.
