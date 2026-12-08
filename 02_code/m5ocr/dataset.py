# -*- coding: utf-8 -*-
"""Read-only access to the official M5HisDoc release.

Layout (set ``M5HISDOC_ROOT`` to override the default ``<repo>/data/M5HisDoc``)::

    M5HisDoc/
      char_dict.txt
      split_train.txt  split_val.txt  split_test.txt
      M5HisDoc_regular/{images,label_textline,label_char}/
      M5HisDoc_hard/{images,label_textline,label_char}/

Subsets are named ``R`` (Regular) and ``H`` (Hard). A page keeps the same id in
both subsets, so one id list serves R and H and the two versions of a page always
fall in the same split.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("M5HISDOC_ROOT", REPO / "data" / "M5HisDoc"))

SUBSETS = {"R": "regular", "H": "hard"}
SPLITS = ("train", "val", "test")


def split_ids(split: str) -> list[str]:
    """Page ids of an official split, in file order."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    return (DATA / f"split_{split}.txt").read_text("utf-8").split()


def _subset_dir(subset: str) -> Path:
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}, expected R or H")
    return DATA / f"M5HisDoc_{SUBSETS[subset]}"


def image_path(subset: str, page_id: str) -> Path:
    return _subset_dir(subset) / "images" / f"{page_id}.jpg"


def label_path(subset: str, page_id: str) -> Path:
    return _subset_dir(subset) / "label_textline" / f"{page_id}.txt"


def load_image(subset: str, page_id: str) -> np.ndarray:
    img = cv2.imread(str(image_path(subset, page_id)), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(image_path(subset, page_id))
    return img


def parse_label_line(raw: str) -> tuple[np.ndarray, str]:
    """``x1,y1,...,xn,yn,text`` -> (polygon n x 2 float32, text).

    Leading fields are read as numbers until the first non-number; the rest is the
    text (empty text is allowed and kept).
    """
    parts = raw.split(",")
    nums: list[float] = []
    for p in parts:
        try:
            nums.append(float(p))
        except ValueError:
            break
    if len(nums) < 8 or len(nums) % 2:
        # A text made only of digits would be swallowed; keep the last field as text.
        if len(nums) % 2 and len(nums) >= 9:
            nums = nums[:-1]
        else:
            raise ValueError(f"bad label line: {raw[:80]!r}")
    text = ",".join(parts[len(nums):])
    return np.asarray(nums, dtype=np.float32).reshape(-1, 2), text


def label_lines(subset: str, page_id: str) -> list[tuple[np.ndarray, str]]:
    """All text lines of a page; ``line_id`` = index in this list (= line in file, from 0)."""
    raw = label_path(subset, page_id).read_text("utf-8").splitlines()
    return [parse_label_line(r) for r in raw if r.strip()]


def char_dict() -> list[str]:
    """Official character list (16,151 entries)."""
    return [c for c in (DATA / "char_dict.txt").read_text("utf-8").splitlines() if c]
