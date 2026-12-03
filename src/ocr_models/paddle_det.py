# -*- coding: utf-8 -*-
"""PaddleOCR text detection wrapper.

Paddle 3.3.1 CPU + PIR/oneDNN crashes on the detection graph; disabling mkldnn
(``enable_mkldnn=False``) works around it.
"""
from __future__ import annotations

import numpy as np


def build(name: str):
    from paddleocr import TextDetection

    return TextDetection(model_name=name, enable_mkldnn=False)


def extract_boxes(out, name: str) -> list[np.ndarray]:
    item = out[0] if isinstance(out, (list, tuple)) else out
    polys = item.json["res"].get("dt_polys", [])
    return [np.asarray(p, dtype=float) for p in polys]