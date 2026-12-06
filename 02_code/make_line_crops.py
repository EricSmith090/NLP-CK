# -*- coding: utf-8 -*-
"""Cut protocol-A line images from the label polygons (plan P1.3).

train : JPEG q95 + PaddleOCR list ``relpath\\ttext\\tw\\th`` (empty labels skipped)
        -> outputs/rec_data/v0/train/{R,H}/..., outputs/rec_data/v0/train_list.txt
val   : PNG + manifest (every line kept, also empty labels)
        -> outputs/crops/val/{R,H}/..., outputs/crops/val/manifest.tsv
        also writes the training-format list outputs/rec_data/v0/val_list.txt
test  : PNG + manifest, and 01_data/test_ids.txt
        -> outputs/crops/test/{R,H}/..., outputs/crops/test/manifest.tsv

Manifest columns: subset, page_id, line_id, path (relative to the manifest folder).
The test split is never written into a training list.

    python 02_code/make_line_crops.py --split val
    python 02_code/make_line_crops.py --split train --workers 10
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m5ocr import dataset as ds  # noqa: E402
from m5ocr.crop import crop_line  # noqa: E402

OUT = ds.REPO / "outputs"


def _job(args):
    split, subset, page_id, out_dir = args
    img = ds.load_image(subset, page_id)
    rows = []
    for line_id, (poly, text) in enumerate(ds.label_lines(subset, page_id)):
        crop = crop_line(img, poly)
        h, w = crop.shape[:2]
        if split == "train":
            rel = f"train/{subset}/{page_id}_{line_id:03d}.jpg"
            cv2.imwrite(str(out_dir / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            rel = f"{subset}/{page_id}_{line_id:03d}.png"
            cv2.imwrite(str(out_dir / rel), crop)
        rows.append((subset, page_id, line_id, rel, text, w, h))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=ds.SPLITS)
    ap.add_argument("--subsets", nargs="+", default=["R", "H"])
    ap.add_argument("--pages", type=int, default=None, help="only the first N pages (debug)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    ids = ds.split_ids(a.split)[: a.pages]
    if a.split == "train":
        out_dir = OUT / "rec_data" / "v0"
    else:
        out_dir = OUT / "crops" / a.split
    for s in a.subsets:
        (out_dir / ("train/" + s if a.split == "train" else s)).mkdir(parents=True, exist_ok=True)

    jobs = [(a.split, s, pid, out_dir) for s in a.subsets for pid in ids]
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(_job, jobs, chunksize=4), 1):
            rows.extend(r)
            if k % 500 == 0:
                print(f"{k}/{len(jobs)} pages, {len(rows)} lines, {time.time() - t0:.0f}s", flush=True)

    if a.split == "train":
        keep = [r for r in rows if r[4]]
        with open(out_dir / "train_list.txt", "w", encoding="utf-8", newline="\n") as f:
            for _s, _p, _l, rel, text, w, h in keep:
                f.write(f"{rel}\t{text}\t{w}\t{h}\n")
        print(f"train_list.txt: {len(keep)} lines ({len(rows) - len(keep)} empty labels skipped)")
    else:
        with open(out_dir / "manifest.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("subset\tpage_id\tline_id\tpath\n")
            for s, p, l, rel, _t, _w, _h in rows:
                f.write(f"{s}\t{p}\t{l}\t{rel}\n")
        print(f"manifest.tsv: {len(rows)} lines")
        if a.split == "val":
            rec = OUT / "rec_data" / "v0"
            rec.mkdir(parents=True, exist_ok=True)
            with open(rec / "val_list.txt", "w", encoding="utf-8", newline="\n") as f:
                for _s, _p, _l, rel, text, w, h in rows:
                    if text:
                        f.write(f"../../crops/val/{rel}\t{text}\t{w}\t{h}\n")
        if a.split == "test" and a.pages is None:
            tid = ds.REPO / "01_data" / "test_ids.txt"
            tid.parent.mkdir(parents=True, exist_ok=True)
            tid.write_text("".join(f"{s}\t{p}\n" for s in a.subsets for p in ids), "utf-8")
            print(f"{tid}: {len(a.subsets) * len(ids)} lines")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
