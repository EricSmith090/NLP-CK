# -*- coding: utf-8 -*-
"""Unit tests for the AR metric, label parsing and the shared line crop (plan section 2)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m5ocr.crop import crop_line  # noqa: E402
from m5ocr.dataset import parse_label_line  # noqa: E402
from m5ocr.metrics import Score, align_counts, normalize  # noqa: E402


def test_guideline_example_is_94_percent():
    # Guideline: N = 100, 3 substitutions, 2 deletions, 1 insertion -> AR 94 %.
    gt = "".join(chr(0x4E00 + i) for i in range(100))
    pred = list(gt)
    for k in (10, 20, 30):                # 3 substitutions
        pred[k] = "X"
    del pred[60]                          # 2 deletions
    del pred[70]
    pred.insert(5, "Y")                   # 1 insertion
    pred = "".join(pred)
    assert align_counts(gt, pred) == (3, 2, 1)
    sc = Score()
    sc.add(gt, pred)
    assert sc.AR == pytest.approx(94.0)
    assert sc.CR == pytest.approx(95.0)


@pytest.mark.parametrize("gt,pred,expected", [
    ("", "", (0, 0, 0)),
    ("abc", "", (0, 3, 0)),
    ("", "ab", (0, 0, 2)),
    ("abc", "abc", (0, 0, 0)),
    ("abc", "axc", (1, 0, 0)),
    ("abcd", "abd", (0, 1, 0)),
    ("abd", "abcd", (0, 0, 1)),
])
def test_align_counts(gt, pred, expected):
    assert align_counts(gt, pred) == expected


def test_totals_are_summed_over_lines_not_averaged():
    sc = Score()
    sc.add("ab", "")          # 2 deletions, N = 2
    sc.add("abcdefgh", "abcdefgh")  # perfect, N = 8
    assert sc.AR == pytest.approx(80.0)   # 1 - 2/10, not mean(0, 100) = 50


def test_empty_label_counts_insertions_only():
    sc = Score()
    sc.add("abcd", "abcd")
    sc.add("", "xy")
    assert (sc.N, sc.I) == (4, 2)
    assert sc.AR == pytest.approx(50.0)


def test_normalize_removes_whitespace_only():
    assert normalize("天 地\t玄　黄\n") == "天地玄黄"
    assert normalize("天 地", strip_spaces=False) == "天 地"


def test_parse_label_line():
    poly, text = parse_label_line("1,2,3,4,5,6,7,8,天地玄黃")
    assert poly.shape == (4, 2) and text == "天地玄黃"
    poly, text = parse_label_line("1,2,3,4,5,6,7,8,9,10,")
    assert poly.shape == (5, 2) and text == ""


def test_vertical_line_is_rotated_ccw():
    img = np.zeros((400, 200, 3), np.uint8)
    img[100:110, 90:110] = 255            # white mark at the TOP of a vertical column
    poly = np.array([[80, 50], [120, 50], [120, 350], [80, 350]], np.float32)
    crop = crop_line(img, poly)
    h, w = crop.shape[:2]
    assert w > h                          # now horizontal
    # top of the column must become the LEFT end of the line
    left, right = crop[:, : w // 2].mean(), crop[:, w // 2:].mean()
    assert left > right


def test_horizontal_line_is_kept():
    img = np.zeros((200, 400, 3), np.uint8)
    poly = np.array([[50, 80], [350, 80], [350, 120], [50, 120]], np.float32)
    h, w = crop_line(img, poly).shape[:2]
    assert w > h
