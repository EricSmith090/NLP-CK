# -*- coding: utf-8 -*-
"""Smoke test (M1.4): 10 Regular + 10 Hard images = 20 images.

Runs PP-OCRv6_medium_rec and RapidOCR small on the first annotated line of each
sampled image and prints a short report. Env gate runs first (M1.0).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from env_check import check  # noqa: E402

check()

from ocr_bench.dataset import load_image, label_lines, sample_ids  # noqa: E402
from ocr_bench.crop import order_quad, rectify  # noqa: E402
from ocr_models import paddle_rec, rapidocr_rec  # noqa: E402

N_PER_SUBSET = 10


def first_crop(subset: str, iid: str):
    img = load_image(subset, iid)
    if img is None:
        return None, None
    lines = label_lines(subset, iid)
    if not lines:
        return None, None
    pts, text = lines[0]
    return rectify(img, order_quad(pts)), text


def main() -> None:
    sampled = sample_ids(N_PER_SUBSET, seed=42)
    print(f"smoke: {N_PER_SUBSET} Regular + {N_PER_SUBSET} Hard = {2 * N_PER_SUBSET} images")
    print("ids:", sampled)

    models = {
        "PP-OCRv6_medium_rec": paddle_rec.build("PP-OCRv6_medium_rec"),
        "rapid_v6_rec_small": rapidocr_rec.build(rapidocr_rec.SMALL),
    }

    for subset in ("regular", "hard"):
        crops, gts = [], []
        for iid in sampled:
            crop, gt = first_crop(subset, iid)
            if crop is not None:
                crops.append(crop)
                gts.append(gt)
        print(f"\n[{subset}] {len(crops)} crops, shapes sample {crops[0].shape}")
        for name, run in models.items():
            t0 = time.perf_counter()
            texts, scores = run(crops)
            dt = time.perf_counter() - t0
            exact = sum(int(p == g) for p, g in zip(texts, gts))
            print(f"  {name}: {dt:.2f}s ({dt / max(len(crops), 1) * 1000:.0f} ms/crop) "
                  f"exact {exact}/{len(crops)}")
            for gt, pred in list(zip(gts, texts))[:3]:
                print(f"    gt={str(gt)[:30]!r} pred={str(pred)[:30]!r}")


if __name__ == "__main__":
    main()