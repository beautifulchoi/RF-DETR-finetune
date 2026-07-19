from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
new_model = importlib.import_module("tools.rfdetr_cli_common").new_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune an RF-DETR segmentation model on a prepared COCO dataset.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--model-variant", choices=("seg-nano", "seg-small", "seg-medium", "seg-large", "seg-xlarge", "seg-2xlarge"), default="seg-nano")
    parser.add_argument("--pretrain-weights")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/custom_csv_mask"))
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    model = new_model(arguments.model_variant, pretrain_weights=arguments.pretrain_weights, resolution=arguments.resolution)
    model.train(
        dataset_dir=str(arguments.dataset_dir),
        output_dir=str(arguments.output_dir),
        epochs=arguments.epochs,
        batch_size=arguments.batch_size,
        grad_accum_steps=arguments.grad_accum_steps,
        num_workers=arguments.num_workers,
        seed=arguments.seed,
        device=arguments.device,
        resolution=arguments.resolution,
        dataset_file="roboflow",
        project="rf-detr-csv-mask",
        run="custom-csv-mask",
    )
    print(f"training output: {arguments.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
