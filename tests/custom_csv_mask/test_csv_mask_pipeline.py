from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import importlib

import pytest
from PIL import Image, ImageDraw

_core = importlib.import_module("tools.csv_mask_core")
_prepare = importlib.import_module("tools.prepare_csv_mask_coco")
_validate = importlib.import_module("tools.validate_coco_dataset")
extract_camera_tag = _core.extract_camera_tag
normalize_split = _core.normalize_split
prepare_dataset = _prepare.prepare_dataset
validate_dataset = _validate.validate_dataset


def _write_image(path: Path, *, mask: bool = False, hole: bool = False) -> None:
    image = Image.new("L" if mask else "RGB", (32, 24), 0 if mask else (40, 80, 120))
    if mask:
        draw = ImageDraw.Draw(image)
        draw.rectangle((2, 3, 8, 9), fill=255)
        draw.rectangle((20, 14, 27, 20), fill=255)
        if hole:
            draw.rectangle((22, 16, 25, 18), fill=0)
    image.save(path)


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_camera_tags_are_boundary_aware_and_case_insensitive() -> None:
    assert extract_camera_tag("scene_CAM2_frame.jpg") == "cam2"
    assert extract_camera_tag("cam3-scene.jpg") == "cam3"
    assert extract_camera_tag("scam1_scene.jpg") is None


def test_split_normalization_accepts_val_alias_only() -> None:
    assert normalize_split("val") == "valid"
    assert normalize_split(" VALID ") == "valid"
    with pytest.raises(ValueError, match="invalid split"):
        normalize_split("holdout")


def test_prepare_converts_components_and_hole_rle(tmp_path: Path) -> None:
    image = tmp_path / "scene_CAM1_frame.png"
    mask = tmp_path / "scene_CAM1_frame_binary.png"
    csv_path = tmp_path / "labels.csv"
    _write_image(image)
    _write_image(mask, mask=True, hole=True)
    _write_csv(csv_path, [{"image": image.name, "mask": mask.name, "split": "val"}])

    output = tmp_path / "prepared"
    prepare_dataset(csv_path, output, image_col="image", mask_col="mask", split_col="split")

    annotation_path = output / "valid" / "_annotations.coco.json"
    payload = json.loads(annotation_path.read_text())
    assert len(payload["annotations"]) == 2
    assert all(isinstance(annotation["segmentation"]["counts"], str) for annotation in payload["annotations"])
    assert payload["annotations"][1]["area"] > 0
    assert (output / "manifest.json").exists()


def test_prepare_supports_absolute_paths_and_union_mode(tmp_path: Path) -> None:
    image = tmp_path / "absolute_cam3_image.png"
    mask = tmp_path / "absolute_cam3_mask.png"
    csv_path = tmp_path / "labels.csv"
    _write_image(image)
    _write_image(mask, mask=True)
    _write_csv(csv_path, [{"image": str(image), "mask": str(mask), "split": "train"}])

    output = tmp_path / "prepared"
    prepare_dataset(
        csv_path,
        output,
        image_col="image",
        mask_col="mask",
        split_col="split",
        instance_mode="union",
    )
    payload = json.loads((output / "train" / "_annotations.coco.json").read_text())
    assert len(payload["annotations"]) == 1


def test_prepare_rejects_split_leakage(tmp_path: Path) -> None:
    image = tmp_path / "cam1_image.png"
    mask = tmp_path / "cam1_mask.png"
    csv_path = tmp_path / "labels.csv"
    _write_image(image)
    _write_image(mask, mask=True)
    _write_csv(
        csv_path,
        [
            {"image": image.name, "mask": mask.name, "split": "train"},
            {"image": image.name, "mask": mask.name, "split": "test"},
        ],
    )
    with pytest.raises(ValueError, match="appears in multiple splits"):
        prepare_dataset(csv_path, tmp_path / "prepared", image_col="image", mask_col="mask", split_col="split")


def test_prepare_rejects_duplicate_rows(tmp_path: Path) -> None:
    image = tmp_path / "cam1_image.png"
    mask = tmp_path / "cam1_mask.png"
    csv_path = tmp_path / "labels.csv"
    _write_image(image)
    _write_image(mask, mask=True)
    _write_csv(
        csv_path,
        [
            {"image": image.name, "mask": mask.name, "split": "train"},
            {"image": image.name, "mask": mask.name, "split": "train"},
        ],
    )
    with pytest.raises(ValueError, match="duplicate image row"):
        prepare_dataset(csv_path, tmp_path / "prepared", image_col="image", mask_col="mask", split_col="split")


def test_prepare_rejects_image_mask_size_mismatch(tmp_path: Path) -> None:
    image = tmp_path / "cam1_image.png"
    mask = tmp_path / "cam1_mask.png"
    csv_path = tmp_path / "labels.csv"
    _write_image(image)
    Image.new("L", (31, 24), 255).save(mask)
    _write_csv(csv_path, [{"image": image.name, "mask": mask.name, "split": "train"}])
    with pytest.raises(ValueError, match="size mismatch"):
        prepare_dataset(csv_path, tmp_path / "prepared", image_col="image", mask_col="mask", split_col="split")


def test_empty_masks_are_excluded_by_default_and_can_be_kept(tmp_path: Path) -> None:
    image = tmp_path / "cam1_empty.png"
    mask = tmp_path / "cam1_empty_mask.png"
    csv_path = tmp_path / "labels.csv"
    _write_image(image)
    Image.new("L", (32, 24), 0).save(mask)
    _write_csv(csv_path, [{"image": image.name, "mask": mask.name, "split": "train"}])

    excluded = tmp_path / "excluded"
    prepare_dataset(csv_path, excluded, image_col="image", mask_col="mask", split_col="split")
    assert json.loads((excluded / "train" / "_annotations.coco.json").read_text())["images"] == []

    kept = tmp_path / "kept"
    prepare_dataset(
        csv_path,
        kept,
        image_col="image",
        mask_col="mask",
        split_col="split",
        keep_empty=True,
    )
    assert len(json.loads((kept / "train" / "_annotations.coco.json").read_text())["images"]) == 1


def test_validation_loads_generated_coco_and_decodes_rle(tmp_path: Path) -> None:
    image = tmp_path / "cam1_image.png"
    mask = tmp_path / "cam1_mask.png"
    valid_image = tmp_path / "cam2_valid_image.png"
    valid_mask = tmp_path / "cam2_valid_mask.png"
    csv_path = tmp_path / "labels.csv"
    _write_image(image)
    _write_image(mask, mask=True)
    _write_image(valid_image)
    _write_image(valid_mask, mask=True)
    _write_csv(
        csv_path,
        [
            {"image": image.name, "mask": mask.name, "split": "train"},
            {"image": valid_image.name, "mask": valid_mask.name, "split": "valid"},
        ],
    )
    output = tmp_path / "prepared"
    prepare_dataset(csv_path, output, image_col="image", mask_col="mask", split_col="split")

    report = validate_dataset(output, allow_unknown_camera=False, overlay_count=1)
    assert report["splits"]["train"]["images"] == 1
    assert report["splits"]["train"]["annotations"] == 2
    assert list((output / "validation_overlays").glob("*.png"))


def test_validation_checks_manifest_sources_and_camera_bucket(tmp_path: Path) -> None:
    image = tmp_path / "cam1_image.png"
    mask = tmp_path / "cam1_mask.png"
    valid_image = tmp_path / "cam2_valid_image.png"
    valid_mask = tmp_path / "cam2_valid_mask.png"
    csv_path = tmp_path / "labels.csv"
    _write_image(image)
    _write_image(mask, mask=True)
    _write_image(valid_image)
    _write_image(valid_mask, mask=True)
    _write_csv(
        csv_path,
        [
            {"image": image.name, "mask": mask.name, "split": "train"},
            {"image": valid_image.name, "mask": valid_mask.name, "split": "valid"},
        ],
    )
    output = tmp_path / "prepared"
    prepare_dataset(csv_path, output, image_col="image", mask_col="mask", split_col="split")
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest[0]["camera"] = "cam4"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported camera"):
        validate_dataset(output)
    manifest[0]["camera"] = "cam1"
    manifest_path.write_text(json.dumps(manifest))
    mask.unlink()
    with pytest.raises(ValueError, match="missing source mask"):
        validate_dataset(output)


@pytest.mark.gpu
def test_one_forward_prediction_from_selected_pretrained_model(tmp_path: Path) -> None:
    if sys.version_info < (3, 10):
        pytest.skip("RF-DETR requires Python 3.10 or newer")
    try:
        import torch
        rfdetr = importlib.import_module("rfdetr")
    except (ImportError, TypeError) as error:
        pytest.skip(f"RF-DETR runtime unavailable: {error}")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    image = tmp_path / "cam1_forward.png"
    _write_image(image)
    model = rfdetr.RFDETRSegNano(device="cuda")
    detections = model.predict(str(image), threshold=0.0, include_source_image=False)
    assert hasattr(detections, "xyxy")
