from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
validate_dataset = importlib.import_module("tools.coco_validation").validate_dataset


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate RF-DETR COCO splits, masks, RLE, and provenance metadata.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--allow-unknown-camera", action="store_true")
    parser.add_argument("--overlay-count", type=int, default=3)
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    report = validate_dataset(arguments.dataset_dir, allow_unknown_camera=arguments.allow_unknown_camera, overlay_count=arguments.overlay_count)
    for split, values in report["splits"].items():
        print(f"{split}: {values['images']} images, {values['annotations']} annotations, {values['empty_masks']} empty masks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
