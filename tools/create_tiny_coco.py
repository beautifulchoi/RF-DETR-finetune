from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from PIL import Image, ImageDraw
import numpy as np

coco_mask = importlib.import_module("pycocotools.mask")


def create_tiny_dataset(output_dir: str | Path) -> None:
    root = Path(output_dir).expanduser().resolve()
    category = {"id": 1, "name": "foreground", "supercategory": "foreground"}
    for split, count in (("train", 2), ("valid", 1), ("test", 1)):
        split_dir = root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        images = []
        annotations = []
        for index in range(count):
            filename = f"tiny_cam{(index % 3) + 1}_{split}_{index}.png"
            image = Image.new("RGB", (48, 36), (35, 65, 95))
            mask = Image.new("L", image.size, 0)
            ImageDraw.Draw(mask).rectangle((8 + index, 7, 22 + index, 20), fill=255)
            ImageDraw.Draw(image).rectangle((8 + index, 7, 22 + index, 20), fill=(220, 220, 220))
            image.save(split_dir / filename)
            encoded = coco_mask.encode(np.asfortranarray(np.asarray(mask, dtype=np.uint8)))
            counts = encoded["counts"]
            if isinstance(counts, bytes):
                counts = counts.decode("ascii")
            bbox = [float(value) for value in coco_mask.toBbox(encoded).tolist()]
            images.append({"id": index + 1, "file_name": filename, "width": 48, "height": 36})
            annotations.append({"id": index + 1, "image_id": index + 1, "category_id": 1, "segmentation": {"size": [36, 48], "counts": counts}, "area": int(coco_mask.area(encoded).item()), "bbox": bbox, "iscrowd": 0})
        payload = {"info": {"description": "tiny RF-DETR COCO smoke dataset", "version": "1.0"}, "licenses": [], "images": images, "annotations": annotations, "categories": [category]}
        (split_dir / "_annotations.coco.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a tiny COCO-RLE dataset for RF-DETR validation smoke tests.")
    parser.add_argument("output_dir", type=Path)
    arguments = parser.parse_args()
    create_tiny_dataset(arguments.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
