# -*- coding: utf-8 -*-
"""Crop / geometry (M1.2): quad ordering, rectify, IoU, matching."""
import numpy as np

from ocr_bench.crop import bbox_of, iou, match, order_quad, rectify


def test_order_quad_axis_aligned():
    pts = np.array([[0, 0], [10, 0], [10, 4], [0, 4]], dtype=np.float32)
    quad = order_quad(pts)
    assert quad.shape == (4, 2)
    tl, tr, br, bl = quad
    assert tl[0] <= tr[0] and tl[1] <= bl[1]
    assert br[0] >= bl[0] and br[1] >= tr[1]


def test_rectify_shape():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    quad = np.array([[0, 0], [20, 0], [20, 4], [0, 4]], dtype=np.float32)
    crop = rectify(img, quad)
    assert crop.size > 0
    assert crop.shape[0] >= 8 and crop.shape[1] >= 8


def test_iou_identical_and_disjoint():
    a = (0, 0, 10, 10)
    assert iou(a, a) == 1.0
    assert iou(a, (20, 20, 30, 30)) == 0.0


def test_match_counts():
    gt = [(0, 0, 10, 10), (20, 20, 30, 30)]
    det = [(0, 0, 10, 10), (100, 100, 110, 110)]  # one TP, one FP, one FN
    tp, fp, fn = match(det, gt)
    assert (tp, fp, fn) == (1, 1, 1)


def test_bbox_of():
    poly = np.array([[1, 2], [5, 2], [5, 8], [1, 8]], dtype=float)
    assert bbox_of(poly) == (1.0, 2.0, 5.0, 8.0)