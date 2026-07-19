from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tools.csv_mask_core import CocoAnnotation

coco_mask = importlib.import_module("pycocotools.mask")


def save_overlay(
    image_path: Path,
    output_path: Path,
    annotations: list[CocoAnnotation],
) -> None:
    with Image.open(image_path) as source:
        image = source.convert("RGBA")
    mask_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    mask_pixels = np.zeros((image.height, image.width), dtype=bool)
    for annotation in annotations:
        decoded = coco_mask.decode(annotation["segmentation"])
        if decoded.ndim == 3:
            decoded = decoded.any(axis=2)
        mask_pixels |= np.asarray(decoded, dtype=bool)
    rgba = np.zeros((image.height, image.width, 4), dtype=np.uint8)
    rgba[mask_pixels] = (255, 40, 40, 100)
    mask_layer.alpha_composite(Image.fromarray(rgba))
    image.alpha_composite(mask_layer)
    draw = ImageDraw.Draw(image)
    for annotation in annotations:
        x, y, width, height = annotation["bbox"]
        draw.rectangle((x, y, x + width, y + height), outline=(20, 220, 60, 255), width=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path)
