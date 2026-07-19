from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Final

VARIANTS: Final = {
    "seg-nano": "RFDETRSegNano",
    "seg-small": "RFDETRSegSmall",
    "seg-medium": "RFDETRSegMedium",
    "seg-large": "RFDETRSegLarge",
    "seg-xlarge": "RFDETRSegXLarge",
    "seg-2xlarge": "RFDETRSeg2XLarge",
}


def model_class(variant: str) -> Any:
    class_name = VARIANTS.get(variant)
    if class_name is None:
        raise ValueError(f"unsupported segmentation model variant {variant!r}; choose from {sorted(VARIANTS)}")
    return getattr(importlib.import_module("rfdetr"), class_name)


def new_model(variant: str, *, pretrain_weights: str | None = None, resolution: int | None = None) -> Any:
    kwargs: dict[str, Any] = {}
    if pretrain_weights is not None:
        kwargs["pretrain_weights"] = pretrain_weights
    if resolution is not None:
        kwargs["resolution"] = resolution
    return model_class(variant)(**kwargs)


def checkpoint_model(checkpoint: Path) -> Any:
    return getattr(importlib.import_module("rfdetr"), "RFDETR").from_checkpoint(str(checkpoint))
