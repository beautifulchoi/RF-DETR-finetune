from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypedDict, Union

import numpy as np
from numpy.typing import NDArray
from PIL import Image

SPLITS: Final = ("train", "valid", "test")
INSTANCE_MODES: Final = ("components", "union")
LINK_MODES: Final = ("copy", "symlink", "hardlink")
CAMERA_RE: Final = re.compile(r"(?<![A-Za-z0-9])cam([123])(?![A-Za-z0-9])", re.IGNORECASE)
JsonValue = Union[str, int, float, bool, None, list["JsonValue"], dict[str, "JsonValue"]]


class Rle(TypedDict):
    size: list[int]
    counts: str


class CocoImage(TypedDict):
    id: int
    file_name: str
    width: int
    height: int


class CocoAnnotation(TypedDict):
    id: int
    image_id: int
    category_id: int
    segmentation: Rle
    area: int
    bbox: list[float]
    iscrowd: int


class CocoCategory(TypedDict):
    id: int
    name: str
    supercategory: str


class CocoPayload(TypedDict):
    images: list[CocoImage]
    annotations: list[CocoAnnotation]
    categories: list[CocoCategory]
    info: dict[str, str]
    licenses: list[str]


class ManifestEntry(TypedDict):
    source_image: str
    source_mask: str
    split: str
    camera: str
    class_name: str
    empty_mask: bool
    output_image: str | None
    component_count: int


class CsvDatasetError(ValueError):
    pass


@dataclass(frozen=True)
class CsvRecord:
    image_path: Path
    mask_path: Path
    split: str
    class_name: str
    camera: str


def extract_camera_tag(filename: str) -> str | None:
    match = CAMERA_RE.search(Path(filename).name)
    return f"cam{match.group(1)}".lower() if match else None


def normalize_split(value: str) -> str:
    split = value.strip().lower()
    if split == "val":
        return "valid"
    if split in SPLITS:
        return split
    raise CsvDatasetError(f"invalid split {value!r}; expected train, val, valid, or test")


def _resolve_path(raw_path: str, csv_path: Path) -> Path:
    path = Path(raw_path.strip()).expanduser()
    return path.resolve() if path.is_absolute() else (csv_path.parent / path).resolve()


def read_csv_records(
    csv_path: Path,
    *,
    image_col: str,
    mask_col: str,
    split_col: str,
    class_col: str | None,
) -> tuple[CsvRecord, ...]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        required = (image_col, mask_col, split_col)
        missing = [column for column in required if column not in fieldnames]
        if class_col is not None and class_col not in fieldnames:
            missing.append(class_col)
        if missing:
            raise CsvDatasetError(f"CSV is missing required column(s): {', '.join(missing)}")

        records: list[CsvRecord] = []
        image_splits: dict[Path, str] = {}
        for row_number, row in enumerate(reader, start=2):
            raw_image = (row.get(image_col) or "").strip()
            raw_mask = (row.get(mask_col) or "").strip()
            if not raw_image or not raw_mask:
                raise CsvDatasetError(f"row {row_number} has an empty image or mask path")
            image_path = _resolve_path(raw_image, csv_path)
            mask_path = _resolve_path(raw_mask, csv_path)
            split = normalize_split(row.get(split_col) or "")
            previous_split = image_splits.get(image_path)
            if previous_split is not None:
                if previous_split != split:
                    raise CsvDatasetError(
                        f"source image {image_path} appears in multiple splits: {previous_split}, {split}"
                    )
                raise CsvDatasetError(f"duplicate image row for source image {image_path}")
            image_splits[image_path] = split
            class_name = (row.get(class_col) or "").strip() if class_col else "foreground"
            if not class_name:
                raise CsvDatasetError(f"row {row_number} has an empty class value")
            camera = extract_camera_tag(image_path.name) or "unknown"
            records.append(CsvRecord(image_path, mask_path, split, class_name, camera))
    if not records:
        raise CsvDatasetError("CSV contains no data rows")
    return tuple(records)


def _load_mask(mask_path: Path, image_path: Path) -> NDArray[np.bool_]:
    try:
        with Image.open(image_path) as image_handle:
            image_handle.load()
            image_size = image_handle.size
        with Image.open(mask_path) as mask_handle:
            mask_handle.load()
            mask_size = mask_handle.size
            mask_array = np.asarray(mask_handle)
    except (OSError, ValueError) as error:
        raise CsvDatasetError(f"could not read image or mask for {image_path}: {error}") from error
    if image_size != mask_size:
        raise CsvDatasetError(f"image/mask size mismatch for {image_path}: {image_size} != {mask_size}")
    if mask_array.ndim == 3:
        mask_array = np.any(mask_array != 0, axis=2)
    return np.asarray(mask_array != 0, dtype=bool)


def _component_masks(mask: NDArray[np.bool_], mode: Literal["components", "union"]) -> tuple[NDArray[np.bool_], ...]:
    if not mask.any():
        return ()
    if mode == "union":
        return (mask,)
    remaining = mask.copy()
    height, width = remaining.shape
    components: list[NDArray[np.bool_]] = []
    ys, xs = np.nonzero(mask)
    for raw_y, raw_x in zip(ys.tolist(), xs.tolist()):
        y, x = int(raw_y), int(raw_x)
        if not remaining[y, x]:
            continue
        stack = [(y, x)]
        coordinates: list[tuple[int, int]] = []
        remaining[y, x] = False
        while stack:
            current_y, current_x = stack.pop()
            coordinates.append((current_y, current_x))
            for neighbor_y in range(max(0, current_y - 1), min(height, current_y + 2)):
                for neighbor_x in range(max(0, current_x - 1), min(width, current_x + 2)):
                    if remaining[neighbor_y, neighbor_x]:
                        remaining[neighbor_y, neighbor_x] = False
                        stack.append((neighbor_y, neighbor_x))
        component = np.zeros_like(mask)
        component_y, component_x = zip(*coordinates)
        component[np.asarray(component_y), np.asarray(component_x)] = True
        components.append(component)
    return tuple(components)
