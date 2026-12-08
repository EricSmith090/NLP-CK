# -*- coding: utf-8 -*-
"""RapidOCR (ONNX) text detection wrapper (small / tiny), rec/cls disabled."""
from __future__ import annotations

import numpy as np

SMALL = "rapid_v6_det_small"
TINY = "rapid_v6_det_tiny"


def build(name: str):
    from rapidocr import RapidOCR
    from rapidocr.utils.typings import ModelType

    base = {"Global.use_det": True, "Global.use_cls": False, "Global.use_rec": False}
    if name == TINY:
        return RapidOCR(params={**base, "Det.model_type": ModelType.TINY})
    return RapidOCR(params=base)


def extract_boxes(out) -> list[np.ndarray]:
    return [np.asarray(b, dtype=float) for b in out.boxes] if len(out.boxes) else []