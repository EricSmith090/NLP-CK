# -*- coding: utf-8 -*-
"""Crop / geometry helpers: minAreaRect -> warpPerspective -> CCW 90 deg.

Detection IoU here is **axis-aligned** on ``minAreaRect`` bounding boxes
limitation: rotated (Hard) quads are compared by their axis-aligned bounding
box, which can over/under-estimate overlap for skewed lines.
"""
from __future__ import annotations

import cv2
import numpy as np


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Reduce polygon points to an ordered 4x2 min-area rectangle.

    Returns points ordered top-left, top-right, bottom-right, bottom-left.
    """
    rect = cv2.minAreaRect(pts.astype(np.float32))
    quad = cv2.boxPoints(rect).astype(np.float32)
    s = quad.sum(axis=1)
    d = np.diff(quad, axis=1)
    tl = quad[np.argmin(s)]
    br = quad[np.argmax(s)]
    tr = quad[np.argmin(d)]
    bl = quad[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def rectify(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-rectify an ordered quad into a horizontal crop."""
    tl, tr, br, bl = quad
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    w = max(int(round(w)), 8)
    h = max(int(round(h)), 8)
    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    crop = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, dst), (w, h))
    # Traditional vertical columns: rotate CCW so top->bottom reads left->right.
    if h > w * 1.25:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop


def bbox_of(poly: np.ndarray) -> tuple[float, float, float, float]:
    """Axis-aligned (x1, y1, x2, y2) bounding box of a polygon."""
    p = np.asarray(poly, dtype=float).reshape(-1, 2)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def iou(a, b) -> float:
    """Axis-aligned IoU of two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    area = (max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter)
    return inter / area if area > 0 else 0.0


def match(det_boxes, gt_boxes, thr: float = 0.5) -> tuple[int, int, int]:
    """Greedy one-to-one matching. Returns (tp, fp, fn)."""
    used: set[int] = set()
    tp = 0
    for g in gt_boxes:
        best, best_i = -1, thr
        for j, d in enumerate(det_boxes):
            if j in used:
                continue
            v = iou(d, g)
            if v > best_i:
                best, best_i = j, v
        if best >= 0:
            used.add(best)
            tp += 1
    return tp, len(det_boxes) - len(used), len(gt_boxes) - tp