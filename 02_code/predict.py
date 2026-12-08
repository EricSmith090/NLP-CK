# -*- coding: utf-8 -*-
"""Run a PP-OCRv6 recogniser on the protocol-A line crops of a manifest (plan P1.4).

The same script, crops and batching serve both models:

    # original PP-OCRv6_medium_rec (official inference model)
    python 02_code/predict.py --model official --manifest outputs/crops/val/manifest.tsv \
        --out outputs/pred/val300_official.jsonl --pages 300
    # fine-tuned model exported with PaddleOCR tools/export_model.py
    python 02_code/predict.py --model outputs/checkpoints/export/xxx --manifest ...

Preprocessing is PaddleX's own: resize to height 48 keeping the aspect ratio, width
capped at 3,200, pad to the widest image of the batch. Crops are sorted by aspect
ratio and grouped so that (images x padded width) stays under ``--budget``; without
a cap, a batch of very long lines crashes an 8 GB GPU.

Output: one JSON object per manifest row, in manifest order, empty outputs included:
``{"subset": "R", "page_id": "image_12", "line_id": 0, "pred": "...", "score": 0.98}``
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# keep PaddleX caches inside the project and skip its online model-source check
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(REPO / "outputs" / ".paddlex"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
# Cap Paddle's GPU pool (read when paddle is imported). Without it every new batch
# shape adds cached blocks: usage climbs to the full 8 GB around padded width 400 and
# the run dies with CUDA out of memory (seen 2026-12-06, both models). Under the cap
# the allocator frees cached blocks instead; peak stays near 4-5 GB, same predictions.
os.environ.setdefault("FLAGS_gpu_memory_limit_mb", "4500")

import cv2  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m5ocr import dataset as ds  # noqa: E402

OFFICIAL_DIR = REPO / "outputs" / "pretrained" / "PP-OCRv6_medium_rec_infer"
REC_H = 48
MAX_W = 3200


def read_manifest(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            r["line_id"] = int(r["line_id"])
            rows.append(r)
    return rows


def padded_width(h: int, w: int) -> int:
    return min(MAX_W, max(320, math.ceil(REC_H * w / h)))


def make_batches(sizes: list[tuple[int, int]], budget: int, max_bs: int) -> list[list[int]]:
    """Group indices sorted by aspect ratio; batch cost = n_images * widest padded width."""
    order = sorted(range(len(sizes)), key=lambda i: sizes[i][1] / sizes[i][0])
    batches, cur, cur_w = [], [], 0
    for i in order:
        w = padded_width(*sizes[i])
        if cur and (max(cur_w, w) * (len(cur) + 1) > budget or len(cur) >= max_bs):
            batches.append(cur)
            cur, cur_w = [], 0
        cur.append(i)
        cur_w = max(cur_w, w)
    if cur:
        batches.append(cur)
    return batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="'official' or an exported inference dir")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pages", type=int, default=None,
                    help="only the first N pages of the split order (val300 check)")
    ap.add_argument("--subsets", nargs="+", default=["R", "H"])
    ap.add_argument("--budget", type=int, default=64 * 320 * 2,
                    help="max images x padded width (40,960 peaks at about 3.5 GB VRAM)")
    ap.add_argument("--max-bs", type=int, default=64)
    ap.add_argument("--device", default="gpu:0")
    a = ap.parse_args()

    rows = [r for r in read_manifest(a.manifest) if r["subset"] in a.subsets]
    if a.pages is not None:
        split = a.manifest.parent.name
        keep = set(ds.split_ids(split)[: a.pages])
        rows = [r for r in rows if r["page_id"] in keep]
    base = a.manifest.parent

    if a.device.startswith("gpu"):
        from m5ocr.gpu_guard import require_free_gpu
        require_free_gpu(4000, "prediction")
    from paddleocr import TextRecognition

    model_dir = OFFICIAL_DIR if a.model == "official" else Path(a.model)
    rec = TextRecognition(model_name="PP-OCRv6_medium_rec", model_dir=str(model_dir), device=a.device)

    t0 = time.time()
    imgs = [cv2.imread(str(base / r["path"]), cv2.IMREAD_COLOR) for r in rows]
    sizes = [im.shape[:2] for im in imgs]
    batches = make_batches(sizes, a.budget, a.max_bs)
    print(f"{len(rows)} lines, {len(batches)} batches, images loaded in {time.time() - t0:.0f}s", flush=True)

    preds: list[tuple[str, float] | None] = [None] * len(rows)
    t1 = time.time()
    for k, b in enumerate(batches, 1):
        out = rec.predict([imgs[i] for i in b], batch_size=len(b))
        for i, res in zip(b, out):
            preds[i] = (res["rec_text"], float(res["rec_score"]))
        if k % 200 == 0:
            print(f"  {k}/{len(batches)} batches, {time.time() - t1:.0f}s", flush=True)
    assert all(p is not None for p in preds)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r, (text, score) in zip(rows, preds):
            f.write(json.dumps({"subset": r["subset"], "page_id": r["page_id"], "line_id": r["line_id"],
                                "pred": text, "score": round(score, 5)}, ensure_ascii=False) + "\n")
    print(f"wrote {a.out} ({len(rows)} lines) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
