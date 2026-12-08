# -*- coding: utf-8 -*-
"""Prepare a small PaddleOCR/PaddleX text-recognition dataset from sample crops.

Writes crops + a ``dataset.txt`` (``relpath\\tlabel``) for the 20-ID sample.
Used only to prove the training pipeline (M2.0) and measure CPU throughput.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(ROOT / "src"))

from ocr_bench.dataset import load_image, label_lines, sample_ids  # noqa: E402
from ocr_bench.crop import order_quad, rectify  # noqa: E402

OUT = ROOT / "outputs" / "train_smoke"
IMG_DIR = OUT / "images"


def main(n_images: int = 20, seed: int = 42) -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    ids = sample_ids(n_images, seed)
    rows = []
    k = 0
    for subset in ("regular", "hard"):
        for iid in ids:
            img = load_image(subset, iid)
            if img is None:
                continue
            for pts, text in label_lines(subset, iid):
                crop = rectify(img, order_quad(pts))
                if crop.size == 0:
                    continue
                name = f"{k:06d}.jpg"
                import cv2
                cv2.imwrite(str(IMG_DIR / name), crop)
                rows.append(f"images/{name}\t{text}")
                k += 1
    (OUT / "dataset.txt").write_text("\n".join(rows) + "\n", "utf-8")
    print(f"wrote {k} crops -> {OUT}")


if __name__ == "__main__":
    main()