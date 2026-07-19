from __future__ import annotations

import hashlib
import importlib
import json
import logging
import shutil
from pathlib import Path
from typing import Literal

import numpy as np

from tools.csv_mask_core import (
    CocoCategory,
    CocoPayload,
    CsvDatasetError,
    CsvRecord,
    ManifestEntry,
    SPLITS,
    _component_masks,
    _load_mask,
)

LOGGER = logging.getLogger(__name__)


def _safe_output_name(source: Path, used_names: set[str]) -> str:
    name = source.name
    if name not in used_names:
        used_names.add(name)
        return name
    digest = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:10]
    candidate = f"{source.stem}__{digest}{source.suffix}"
    if candidate in used_names:
        raise CsvDatasetError(f"deterministic output name collision for {source}")
    used_names.add(candidate)
    return candidate


def _materialize_image(source: Path, destination: Path, mode: Literal["copy", "symlink", "hardlink"]) -> None:
    if destination.exists() or destination.is_symlink():
        if destination.is_file() and destination.samefile(source):
            return
        raise CsvDatasetError(f"output image already exists: {destination}")
    if mode == "copy":
        shutil.copy2(source, destination)
    elif mode == "symlink":
        destination.symlink_to(source)
    else:
        destination.hardlink_to(source)


def prepare_records(
    records: tuple[CsvRecord, ...],
    output_dir: Path,
    *,
    instance_mode: Literal["components", "union"],
    keep_empty: bool,
    link_mode: Literal["copy", "symlink", "hardlink"],
) -> tuple[dict[str, CocoPayload], list[ManifestEntry]]:
    coco_mask = importlib.import_module("pycocotools.mask")
    used_names = {split: set() for split in SPLITS}
    coco_by_split: dict[str, CocoPayload] = {
        split: {"images": [], "annotations": [], "categories": [], "info": {}, "licenses": []} for split in SPLITS
    }
    manifests: list[ManifestEntry] = []
    classes = {record.class_name for record in records}
    categories: list[CocoCategory] = [{"id": index, "name": name, "supercategory": "foreground"} for index, name in enumerate(sorted(classes), 1)]
    category_ids = {item["name"]: item["id"] for item in categories}
    image_ids = {split: 0 for split in SPLITS}
    annotation_ids = {split: 0 for split in SPLITS}

    for record in records:
        mask = _load_mask(record.mask_path, record.image_path)
        components = _component_masks(mask, instance_mode)
        if not components and not keep_empty:
            LOGGER.warning("excluding empty mask for %s", record.image_path)
            manifests.append(
                {"source_image": str(record.image_path), "source_mask": str(record.mask_path), "split": record.split, "camera": record.camera, "class_name": record.class_name, "empty_mask": True, "output_image": None, "component_count": 0}
            )
            continue

        split = record.split
        output_name = _safe_output_name(record.image_path, used_names[split])
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        _materialize_image(record.image_path, split_dir / output_name, link_mode)
        image_ids[split] += 1
        image_id = image_ids[split]
        coco = coco_by_split[split]
        coco["images"].append({"id": image_id, "file_name": output_name, "width": int(mask.shape[1]), "height": int(mask.shape[0])})
        for component in components:
            encoded = coco_mask.encode(np.asfortranarray(component.astype(np.uint8)))
            encoded_area = int(coco_mask.area(encoded).item())
            bbox = [float(value) for value in coco_mask.toBbox(encoded).tolist()]
            counts = encoded["counts"].decode("ascii") if isinstance(encoded["counts"], bytes) else encoded["counts"]
            annotation_ids[split] += 1
            coco["annotations"].append({"id": annotation_ids[split], "image_id": image_id, "category_id": category_ids[record.class_name], "segmentation": {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}, "area": encoded_area, "bbox": bbox, "iscrowd": 0})
        manifests.append(
            {"source_image": str(record.image_path), "source_mask": str(record.mask_path), "split": split, "camera": record.camera, "class_name": record.class_name, "empty_mask": not bool(components), "output_image": f"{split}/{output_name}", "component_count": len(components)}
        )

    for split in SPLITS:
        payload = coco_by_split[split]
        payload["categories"] = categories
        payload["info"] = {"description": "RF-DETR CSV binary-mask conversion", "version": "1.0"}
        payload["licenses"] = []
    return coco_by_split, manifests


def write_prepared_dataset(
    records: tuple[CsvRecord, ...],
    output_dir: Path,
    *,
    instance_mode: Literal["components", "union"],
    keep_empty: bool,
    link_mode: Literal["copy", "symlink", "hardlink"],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    coco_by_split, manifests = prepare_records(records, output_dir, instance_mode=instance_mode, keep_empty=keep_empty, link_mode=link_mode)
    for split in SPLITS:
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        (split_dir / "_annotations.coco.json").write_text(json.dumps(coco_by_split[split], indent=2), encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
