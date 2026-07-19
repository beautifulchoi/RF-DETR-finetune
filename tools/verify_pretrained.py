from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
common = importlib.import_module("tools.rfdetr_cli_common")
VARIANTS = common.VARIANTS
new_model = common.new_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record RF-DETR pretrained-weight cache behavior.")
    parser.add_argument("--model-variant", choices=tuple(VARIANTS), default="seg-nano")
    parser.add_argument("--rf-home", type=Path, default=Path(".rf_home_check"))
    parser.add_argument("--output", type=Path, default=Path("pretrained_verification.json"))
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    arguments.rf_home.mkdir(parents=True, exist_ok=True)
    os.environ["RF_HOME"] = str(arguments.rf_home.resolve())
    model_filename = {"seg-nano": "rf-detr-seg-nano.pt", "seg-small": "rf-detr-seg-small.pt", "seg-medium": "rf-detr-seg-medium.pt", "seg-large": "rf-detr-seg-large.pt", "seg-xlarge": "rf-detr-seg-xlarge.pt", "seg-2xlarge": "rf-detr-seg-xxlarge.pt"}[arguments.model_variant]
    before = arguments.rf_home / model_filename
    existed_before = before.exists()
    model = new_model(arguments.model_variant)
    after = before.exists()
    record = {"model_class": type(model).__name__, "checkpoint_filename": model_filename, "cache_path": str(before), "existed_before_construction": existed_before, "exists_after_construction": after, "offline_fallback": "Set RF_HOME to a directory containing the exact checkpoint filename before construction."}
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
