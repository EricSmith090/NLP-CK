# -*- coding: utf-8 -*-
"""Dataset access for M5HisDoc (split ids, images, text-line labels).

Path layout (read-only, never modified)::

    data/M5HisDoc/
      char_dict.txt
      split_train.txt / split_val.txt / split_test.txt
      M5HisDoc_regular/{images,label_textline,label_char}/
      M5HisDoc_hard/{images,label_textline,label_char}/
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "M5HisDoc"
REPORT = ROOT / "data" / "Report"

SUBSETS = ("regular", "hard")
SPLITS = ("train", "val", "test")


def split_ids(split: str) -> list[str]:
    """Return image ids for a split ('train' | 'val' | 'test')."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    return (DATA / f"split_{split}.txt").read_text("utf-8").splitlines()


def test_ids(limit: int | None = None, offset: int = 0) -> list[str]:
    ids = split_ids("test")[offset:]
    if limit is not None:
        ids = ids[:limit]
    return ids


def sample_ids(n: int, seed: int = 42, split: str = "test") -> list[str]:
    """Deterministic sorted sample of ``n`` ids from a split."""
    ids = split_ids(split)
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


def image_path(subset: str, image_id: str) -> Path:
    return DATA / f"M5HisDoc_{subset}" / "images" / f"{image_id}.jpg"


def label_path(subset: str, image_id: str) -> Path:
    return DATA / f"M5HisDoc_{subset}" / "label_textline" / f"{image_id}.txt"


def load_image(subset: str, image_id: str) -> np.ndarray | None:
    return cv2.imread(str(image_path(subset, image_id)))


def label_lines(subset: str, image_id: str) -> list[tuple[np.ndarray, str]]:
    """Return ``(polygon_points Nx2 float32, text)`` for each annotated line.

    Regular labels are 4-point quads; Hard labels may be long polygons tracing
    distorted/curved lines. Conversion to an ordered min-area rectangle is done
    in :mod:`ocr_bench.crop`.
    """
    path = label_path(subset, image_id)
    out: list[tuple[np.ndarray, str]] = []
    for raw in path.read_text("utf-8").splitlines():
        parts = raw.rsplit(",", 1)
        if len(parts) != 2:
            continue
        try:
            nums = [float(x) for x in parts[0].split(",")]
        except ValueError:
            continue
        if len(nums) < 8 or len(nums) % 2:
            continue
        pts = np.array(nums, dtype=np.float32).reshape(-1, 2)
        out.append((pts, parts[1]))
    return out