# -*- coding: utf-8 -*-
"""Protocol-A line crop, shared by every model.

polygon -> cv2.minAreaRect -> warpPerspective -> rotate 90 deg CCW when the line is
vertical (h > 1.25 w), so a top-to-bottom column reads left-to-right as PP-OCRv6
expects. Same recipe as the original ``src/ocr_bench/crop.py``.
"""
from __future__ import annotations

import cv2
import numpy as np

VERTICAL_RATIO = 1.25


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Min-area rectangle of the polygon, ordered TL, TR, BR, BL."""
    rect = cv2.minAreaRect(np.asarray(pts, dtype=np.float32))
    quad = cv2.boxPoints(rect).astype(np.float32)
    s = quad.sum(axis=1)
    d = np.diff(quad, axis=1).ravel()
    return np.array([quad[np.argmin(s)], quad[np.argmin(d)], quad[np.argmax(s)], quad[np.argmax(d)]],
                    dtype=np.float32)


def rectify(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    w = max(int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))), 8)
    h = max(int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))), 8)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    crop = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, dst), (w, h))
    if h > w * VERTICAL_RATIO:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop


def crop_line(image: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    return rectify(image, order_quad(polygon))
