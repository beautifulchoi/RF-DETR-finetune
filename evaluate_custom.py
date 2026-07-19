from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
checkpoint_model = importlib.import_module("tools.rfdetr_cli_common").checkpoint_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate an RF-DETR checkpoint with native COCO evaluation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("evaluation.json"))
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    model = checkpoint_model(arguments.checkpoint)
    metrics = model.evaluate(split=arguments.split, dataset_dir=str(arguments.dataset_dir), batch_size=arguments.batch_size, num_workers=arguments.num_workers, device=arguments.device, dataset_file="roboflow")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
