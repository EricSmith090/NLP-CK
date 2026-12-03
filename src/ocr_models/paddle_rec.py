# -*- coding: utf-8 -*-
"""PaddleOCR text recognition wrapper (medium / small / tiny, v5 / v6)."""
from __future__ import annotations

import numpy as np


def build(name: str):
    """Return ``run(crops) -> (texts, scores)`` for a PaddleOCR rec model."""
    from paddleocr import TextRecognition

    model = TextRecognition(model_name=name)

    def run(crops: list[np.ndarray]):
        outs = model.predict(list(crops))
        if not isinstance(outs, (list, tuple)):
            outs = [outs]
        texts, scores = [], []
        for o in outs:
            res = o.json["res"]
            texts.append(res.get("rec_text", ""))
            scores.append(float(res.get("rec_score", 0.0)))
        return texts, scores

    return run