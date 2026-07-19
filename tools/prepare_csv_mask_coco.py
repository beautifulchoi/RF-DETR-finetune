from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
core_module = importlib.import_module("tools.csv_mask_core")
output_module = importlib.import_module("tools.csv_mask_output")
INSTANCE_MODES = core_module.INSTANCE_MODES
LINK_MODES = core_module.LINK_MODES
CsvDatasetError = core_module.CsvDatasetError
read_csv_records = core_module.read_csv_records
write_prepared_dataset = output_module.write_prepared_dataset


def prepare_dataset(
    csv_path: str | Path,
    output_dir: str | Path,
    *,
    image_col: str,
    mask_col: str,
    split_col: str,
    class_col: str | None = None,
    instance_mode: Literal["components", "union"] = "components",
    keep_empty: bool = False,
    link_mode: Literal["copy", "symlink", "hardlink"] = "copy",
) -> None:
    if instance_mode not in INSTANCE_MODES:
        raise CsvDatasetError(f"instance mode must be one of {INSTANCE_MODES}, got {instance_mode!r}")
    if link_mode not in LINK_MODES:
        raise CsvDatasetError(f"link mode must be one of {LINK_MODES}, got {link_mode!r}")
    source = Path(csv_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    records = read_csv_records(source, image_col=image_col, mask_col=mask_col, split_col=split_col, class_col=class_col)
    write_prepared_dataset(records, destination, instance_mode=instance_mode, keep_empty=keep_empty, link_mode=link_mode)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert CSV image and binary-mask rows to RF-DETR COCO folders.")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--image-col", required=True)
    parser.add_argument("--mask-col", required=True)
    parser.add_argument("--split-col", required=True)
    parser.add_argument("--class-col")
    parser.add_argument("--instance-mode", choices=INSTANCE_MODES, default="components")
    parser.add_argument("--keep-empty", action="store_true")
    parser.add_argument("--link-mode", choices=LINK_MODES, default="copy")
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    prepare_dataset(
        arguments.csv_path,
        arguments.output_dir,
        image_col=arguments.image_col,
        mask_col=arguments.mask_col,
        split_col=arguments.split_col,
        class_col=arguments.class_col,
        instance_mode=arguments.instance_mode,
        keep_empty=arguments.keep_empty,
        link_mode=arguments.link_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
