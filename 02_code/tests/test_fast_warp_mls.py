# -*- coding: utf-8 -*-
"""FastWarpMLS must reproduce PaddleOCR's WarpMLS (TIA augmentation)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
ORIG = CODE.parent / "third_party" / "PaddleOCR" / "ppocr" / "data" / "imaug" / "text_image_aug" / "warp_mls.py"
sys.path.insert(0, str(CODE))
from m5ocr.fast_warp_mls import FastWarpMLS  # noqa: E402


def _orig_cls():
    if not ORIG.exists():
        pytest.skip("third_party/PaddleOCR missing (plan P1.1)")
    spec = importlib.util.spec_from_file_location("warp_mls_orig", ORIG)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.WarpMLS


@pytest.mark.parametrize("w,h", [(400, 48), (90, 40), (1500, 64)])
def test_matches_original(w, h):
    WarpMLS = _orig_cls()
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:h, 0:w]
    # smooth test image: a 0.5 px shift must only change a pixel slightly
    img = np.stack([xx * 255 / w, yy * 255 / h, 128 + 60 * np.sin(xx / 7.0)], -1).astype(np.uint8)
    src = [[x, y] for x in np.linspace(0, w - 1, 5) for y in (0, h - 1)]
    dst = [[x + rng.uniform(-h / 4, h / 4), y + rng.uniform(-h / 4, h / 4)] for x, y in src]

    orig = WarpMLS(img, src, dst, w, h)
    orig.calc_delta()
    fast = FastWarpMLS(img, src, dst, w, h)
    xs, ys, rdx, rdy = fast.calc_delta()
    xi, yi = xs.astype(int), ys.astype(int)
    # identical displacement at the grid nodes
    np.testing.assert_allclose(rdx, orig.rdx[np.ix_(yi, xi)], atol=1e-2)
    np.testing.assert_allclose(rdy, orig.rdy[np.ix_(yi, xi)], atol=1e-2)
    # same image up to interpolation rounding
    diff = np.abs(orig.gen_img().astype(int) - fast.gen_img(xs, ys, rdx, rdy).astype(int))
    assert diff.mean() < 1.0
    assert np.percentile(diff, 99) <= 3
