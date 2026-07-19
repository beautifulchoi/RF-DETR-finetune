from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
checkpoint_model = importlib.import_module("tools.rfdetr_cli_common").checkpoint_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RF-DETR checkpoint inference and save visualized predictions.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--images", type=Path, nargs="*")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=Path("predictions"))
    return parser


def _dataset_test_images(dataset_dir: Path) -> list[Path]:
    payload = json.loads((dataset_dir / "test" / "_annotations.coco.json").read_text(encoding="utf-8"))
    return [dataset_dir / "test" / image["file_name"] for image in payload["images"]]


def _save_prediction(image_path: Path, output_path: Path, detections: object) -> dict[str, object]:
    with Image.open(image_path) as source:
        image = source.convert("RGBA")
    draw = ImageDraw.Draw(image)
    boxes = np.asarray(getattr(detections, "xyxy", np.empty((0, 4))))
    scores = np.asarray(getattr(detections, "confidence", np.empty((0,))))
    classes = np.asarray(getattr(detections, "class_id", np.empty((0,), dtype=int)))
    masks = getattr(detections, "mask", None)
    records: list[dict[str, object]] = []
    for index, box in enumerate(boxes.tolist()):
        x1, y1, x2, y2 = [float(value) for value in box]
        draw.rectangle((x1, y1, x2, y2), outline=(30, 220, 60, 255), width=2)
        has_mask = masks is not None and index < len(masks)
        if has_mask and masks is not None:
            mask = np.asarray(masks[index], dtype=bool)
            rgba = np.zeros((image.height, image.width, 4), dtype=np.uint8)
            rgba[mask] = (255, 40, 40, 100)
            image.alpha_composite(Image.fromarray(rgba))
        records.append({"xyxy": [x1, y1, x2, y2], "confidence": float(scores[index]), "class_id": int(classes[index]), "has_mask": has_mask})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path)
    return {"image": str(image_path), "prediction_count": len(records), "predictions": records}


def main() -> int:
    arguments = _parser().parse_args()
    images = arguments.images or (_dataset_test_images(arguments.dataset_dir) if arguments.dataset_dir else [])
    if not images:
        raise SystemExit("provide --images or --dataset-dir")
    model = checkpoint_model(arguments.checkpoint)
    summary = []
    for image_path in images:
        detections = model.predict(str(image_path), threshold=arguments.confidence, include_source_image=False)
        summary.append(_save_prediction(image_path, arguments.output_dir / image_path.name, detections))
    (arguments.output_dir / "predictions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"predictions: {arguments.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
