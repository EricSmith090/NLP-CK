# -*- coding: utf-8 -*-
"""RapidOCR (ONNX) text recognition wrapper (small / tiny)."""
from __future__ import annotations

import numpy as np

SMALL = "rapid_v6_rec_small"
TINY = "rapid_v6_rec_tiny"


def build(name: str):
    """Return ``run(crops) -> (texts, scores)`` for a RapidOCR rec model."""
    from rapidocr import RapidOCR
    from rapidocr.utils.typings import ModelType

    if name == TINY:
        model = RapidOCR(params={"Rec.model_type": ModelType.TINY})
    else:
        model = RapidOCR()

    def run(crops: list[np.ndarray]):
        out = model.recognize_txt(list(crops))
        return list(out.txts), [float(x) for x in out.scores]

    return run