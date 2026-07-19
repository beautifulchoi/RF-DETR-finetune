from __future__ import annotations

import json
import importlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Final, TypedDict, Union

import numpy as np
from PIL import Image
coco_mask = importlib.import_module("pycocotools.mask")
COCO = importlib.import_module("pycocotools.coco").COCO

overlay_module = importlib.import_module("tools.coco_overlay")
core_module = importlib.import_module("tools.csv_mask_core")
save_overlay = overlay_module.save_overlay
CocoAnnotation = core_module.CocoAnnotation
CocoCategory = core_module.CocoCategory
CocoImage = core_module.CocoImage
ManifestEntry = core_module.ManifestEntry
SPLITS = core_module.SPLITS
extract_camera_tag = core_module.extract_camera_tag

JsonValue = Union[str, int, float, bool, None, list["JsonValue"], dict[str, "JsonValue"]]
TOLERANCE: Final = 1e-4
KNOWN_CAMERAS: Final = frozenset(("cam1", "cam2", "cam3"))


class CocoValidationError(ValueError):
    pass


class SplitReport(TypedDict):
    images: int
    annotations: int
    empty_masks: int
    camera_counts: dict[str, int]
    class_counts: dict[str, int]
    component_count_distribution: dict[str, int]


class ValidationReport(TypedDict):
    dataset_dir: str
    splits: dict[str, SplitReport]


def _as_dict(value: JsonValue, context: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise CocoValidationError(f"{context} must be a JSON object")
    return value


def _as_list(value: JsonValue, context: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise CocoValidationError(f"{context} must be a JSON array")
    return value


def _as_int(value: JsonValue, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CocoValidationError(f"{context} must be an integer")
    return value


def _as_str(value: JsonValue, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise CocoValidationError(f"{context} must be a non-empty string")
    return value


def _as_number(value: JsonValue, context: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CocoValidationError(f"{context} must be a number")
    return value


def _parse_payload(path: Path) -> tuple[list[CocoImage], list[CocoAnnotation], list[CocoCategory]]:
    try:
        raw: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CocoValidationError(f"malformed COCO JSON at {path}: {error}") from error
    payload = _as_dict(raw, str(path))
    images: list[CocoImage] = []
    for index, raw_image in enumerate(_as_list(payload.get("images"), f"{path}.images")):
        item = _as_dict(raw_image, f"{path}.images[{index}]")
        images.append({"id": _as_int(item.get("id"), "image id"), "file_name": _as_str(item.get("file_name"), "file_name"), "width": _as_int(item.get("width"), "image width"), "height": _as_int(item.get("height"), "image height")})
    categories: list[CocoCategory] = []
    for index, raw_category in enumerate(_as_list(payload.get("categories"), f"{path}.categories")):
        item = _as_dict(raw_category, f"{path}.categories[{index}]")
        categories.append({"id": _as_int(item.get("id"), "category id"), "name": _as_str(item.get("name"), "category name"), "supercategory": str(item.get("supercategory") or "foreground")})
    annotations: list[CocoAnnotation] = []
    for index, raw_annotation in enumerate(_as_list(payload.get("annotations"), f"{path}.annotations")):
        item = _as_dict(raw_annotation, f"{path}.annotations[{index}]")
        segmentation = _as_dict(item.get("segmentation"), f"annotation {index} segmentation")
        size = _as_list(segmentation.get("size"), f"annotation {index} segmentation size")
        counts = segmentation.get("counts")
        if len(size) != 2 or not all(isinstance(value, int) for value in size) or not isinstance(counts, str):
            raise CocoValidationError(f"annotation {index} has invalid JSON-safe RLE")
        bbox_value = _as_list(item.get("bbox"), f"annotation {index} bbox")
        if len(bbox_value) != 4:
            raise CocoValidationError(f"annotation {index} has invalid bbox")
        bbox = [_as_number(value, f"annotation {index} bbox") for value in bbox_value]
        annotations.append({"id": _as_int(item.get("id"), "annotation id"), "image_id": _as_int(item.get("image_id"), "annotation image id"), "category_id": _as_int(item.get("category_id"), "annotation category id"), "segmentation": {"size": [_as_int(size[0], "RLE height"), _as_int(size[1], "RLE width")], "counts": counts}, "area": _as_int(item.get("area"), "annotation area"), "bbox": [float(value) for value in bbox], "iscrowd": _as_int(item.get("iscrowd", 0), "iscrowd")})
    return images, annotations, categories


def _load_manifest(dataset_dir: Path) -> tuple[ManifestEntry, ...]:
    path = dataset_dir / "manifest.json"
    if not path.exists():
        return ()
    try:
        raw: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CocoValidationError(f"malformed manifest at {path}: {error}") from error
    entries: list[ManifestEntry] = []
    for index, raw_entry in enumerate(_as_list(raw, str(path))):
        item = _as_dict(raw_entry, f"manifest[{index}]")
        output_image = item.get("output_image")
        if output_image is not None and not isinstance(output_image, str):
            raise CocoValidationError(f"manifest[{index}].output_image must be a string or null")
        entries.append({"source_image": _as_str(item.get("source_image"), "manifest source_image"), "source_mask": _as_str(item.get("source_mask"), "manifest source_mask"), "split": _as_str(item.get("split"), "manifest split"), "camera": _as_str(item.get("camera"), "manifest camera"), "class_name": _as_str(item.get("class_name"), "manifest class_name"), "empty_mask": bool(item.get("empty_mask")), "output_image": output_image, "component_count": _as_int(item.get("component_count"), "manifest component_count")})
    return tuple(entries)


def _check_manifest(entries: tuple[ManifestEntry, ...]) -> dict[str, ManifestEntry]:
    source_splits: dict[str, str] = {}
    by_output: dict[str, ManifestEntry] = {}
    for entry in entries:
        if entry["split"] not in SPLITS:
            raise CocoValidationError(f"manifest has invalid split {entry['split']!r}")
        if entry["camera"] not in KNOWN_CAMERAS and entry["camera"] != "unknown":
            raise CocoValidationError(f"manifest has unsupported camera tag {entry['camera']!r}")
        previous = source_splits.get(entry["source_image"])
        if previous is not None and previous != entry["split"]:
            raise CocoValidationError(f"source image {entry['source_image']} appears in multiple splits")
        if previous is not None:
            raise CocoValidationError(f"duplicate source image row for {entry['source_image']}")
        source_splits[entry["source_image"]] = entry["split"]
        output_image = entry["output_image"]
        if output_image is not None:
            if output_image in by_output:
                raise CocoValidationError(f"duplicate output image {output_image} in manifest")
            by_output[output_image] = entry
    return by_output


def _validate_manifest_sources(entries: tuple[ManifestEntry, ...]) -> None:
    for entry in entries:
        image_path = Path(entry["source_image"]).expanduser()
        mask_path = Path(entry["source_mask"]).expanduser()
        if not image_path.exists():
            raise CocoValidationError(f"missing source image file: {image_path}")
        if not mask_path.exists():
            raise CocoValidationError(f"missing source mask file: {mask_path}")
        try:
            with Image.open(image_path) as image_handle:
                image_handle.verify()
            with Image.open(mask_path) as mask_handle:
                mask_handle.verify()
            with Image.open(image_path) as image_handle, Image.open(mask_path) as mask_handle:
                if image_handle.size != mask_handle.size:
                    raise CocoValidationError(
                        f"source image/mask size mismatch: {image_path} != {mask_path}"
                    )
        except (OSError, ValueError) as error:
            raise CocoValidationError(f"unreadable source image or mask: {error}") from error


def _validate_split(dataset_dir: Path, split: str, allow_unknown_camera: bool, overlay_count: int, manifest: dict[str, ManifestEntry]) -> SplitReport:
    split_dir = dataset_dir / split
    annotation_path = split_dir / "_annotations.coco.json"
    if not annotation_path.exists():
        raise CocoValidationError(f"missing COCO annotation file: {annotation_path}")
    images, annotations, categories = _parse_payload(annotation_path)
    try:
        COCO(str(annotation_path))
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise CocoValidationError(f"pycocotools could not load {annotation_path}: {error}") from error
    image_by_id = {image["id"]: image for image in images}
    category_by_id = {category["id"]: category for category in categories}
    if len(image_by_id) != len(images) or len(category_by_id) != len(categories):
        raise CocoValidationError(f"duplicate image or category IDs in {annotation_path}")
    annotations_by_image: dict[int, list[CocoAnnotation]] = defaultdict(list)
    class_counts: Counter[str] = Counter()
    for annotation in annotations:
        if annotation["image_id"] not in image_by_id:
            raise CocoValidationError(f"annotation {annotation['id']} references missing image {annotation['image_id']}")
        if annotation["category_id"] not in category_by_id:
            raise CocoValidationError(f"annotation {annotation['id']} references missing category {annotation['category_id']}")
        image = image_by_id[annotation["image_id"]]
        x, y, width, height = annotation["bbox"]
        if not all(math.isfinite(value) for value in (x, y, width, height)) or x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > image["width"] + TOLERANCE or y + height > image["height"] + TOLERANCE:
            raise CocoValidationError(f"annotation {annotation['id']} has an invalid bounding box")
        if annotation["area"] <= 0:
            raise CocoValidationError(f"annotation {annotation['id']} has a non-positive area")
        decoded = coco_mask.decode(annotation["segmentation"])
        if decoded.ndim == 3:
            decoded = decoded.any(axis=2)
        if decoded.shape != (image["height"], image["width"]):
            raise CocoValidationError(f"annotation {annotation['id']} segmentation dimensions do not match image")
        decoded_area = int(np.asarray(decoded, dtype=bool).sum())
        if decoded_area != annotation["area"]:
            raise CocoValidationError(f"annotation {annotation['id']} area does not match decoded segmentation")
        decoded_rle = coco_mask.encode(np.asfortranarray(decoded.astype(np.uint8)))
        decoded_bbox = [float(value) for value in coco_mask.toBbox(decoded_rle).tolist()]
        if any(abs(left - right) > TOLERANCE for left, right in zip(decoded_bbox, annotation["bbox"])):
            raise CocoValidationError(f"annotation {annotation['id']} bbox does not match decoded segmentation")
        annotations_by_image[annotation["image_id"]].append(annotation)
        class_counts[category_by_id[annotation["category_id"]]["name"]] += 1

    camera_counts: Counter[str] = Counter()
    empty_masks = 0
    component_counts: Counter[str] = Counter()
    overlays = 0
    for image in images:
        file_name = image["file_name"]
        image_path = (split_dir / file_name).resolve()
        try:
            image_path.relative_to(split_dir.resolve())
        except ValueError as error:
            raise CocoValidationError(f"image path escapes split directory: {file_name}") from error
        if not image_path.exists():
            raise CocoValidationError(f"missing image file: {image_path}")
        try:
            with Image.open(image_path) as image_handle:
                image_handle.verify()
            with Image.open(image_path) as image_handle:
                if image_handle.size != (image["width"], image["height"]):
                    raise CocoValidationError(f"COCO dimensions do not match image file: {image_path}")
        except (OSError, ValueError) as error:
            raise CocoValidationError(f"unreadable image file {image_path}: {error}") from error
        annotations_for_image = annotations_by_image.get(image["id"], [])
        if not annotations_for_image:
            empty_masks += 1
        manifest_key = f"{split}/{file_name}"
        if manifest and manifest_key not in manifest:
            raise CocoValidationError(f"COCO image is missing from manifest: {manifest_key}")
        entry = manifest.get(manifest_key)
        camera = entry["camera"] if entry else extract_camera_tag(file_name) or "unknown"
        if camera == "unknown" and not allow_unknown_camera:
            raise CocoValidationError(f"image {file_name} has no cam1/cam2/cam3 tag; pass --allow-unknown-camera")
        camera_counts[camera] += 1
        component_counts[str(entry["component_count"] if entry else len(annotations_for_image))] += 1
        if annotations_for_image and overlays < overlay_count:
            save_overlay(image_path, dataset_dir / "validation_overlays" / f"{split}_{image['id']}.png", annotations_for_image)
            overlays += 1
    return {"images": len(images), "annotations": len(annotations), "empty_masks": empty_masks, "camera_counts": dict(sorted(camera_counts.items())), "class_counts": dict(sorted(class_counts.items())), "component_count_distribution": dict(sorted(component_counts.items()))}


def validate_dataset(dataset_dir: str | Path, *, allow_unknown_camera: bool = False, overlay_count: int = 3) -> ValidationReport:
    root = Path(dataset_dir).expanduser().resolve()
    entries = _load_manifest(root)
    _validate_manifest_sources(entries)
    manifest = _check_manifest(entries)
    reports = {split: _validate_split(root, split, allow_unknown_camera, overlay_count, manifest) for split in SPLITS}
    if reports["train"]["images"] == 0:
        raise CocoValidationError("train split is empty")
    if reports["valid"]["images"] == 0:
        raise CocoValidationError("valid split is empty")
    report: ValidationReport = {"dataset_dir": str(root), "splits": reports}
    (root / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
