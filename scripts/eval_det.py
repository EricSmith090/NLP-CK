# -*- coding: utf-8 -*-
"""Text-line detection reliability on M5HisDoc test split.

Supports both RapidOCR ONNX det models and PaddleOCR det models. Paddle det
runs with ``enable_mkldnn=False`` (Paddle 3.3.1 CPU + PIR/oneDNN crashes on the
detection graph otherwise).

Matching IoU is **axis-aligned** on ``minAreaRect`` bounding boxes; rotated
(Hard) quads are compared by their axis-aligned bbox (limitation for skewed
lines).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from env_check import check  # noqa: E402

check()

from ocr_bench.dataset import REPORT, load_image, label_lines, sample_ids  # noqa: E402
from ocr_bench.crop import bbox_of, match  # noqa: E402
from ocr_models import paddle_det, rapidocr_det  # noqa: E402

PADDLE_PREFIX = "PP-OCR"


def build(name: str):
    if name.startswith(PADDLE_PREFIX):
        return paddle_det.build(name), True
    return rapidocr_det.build(name), False


def extract_boxes(out, name: str):
    if name.startswith(PADDLE_PREFIX):
        return paddle_det.extract_boxes(out, name)
    return rapidocr_det.extract_boxes(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-images", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="sample20")
    ap.add_argument("--models", nargs="+", default=[rapidocr_det.SMALL, rapidocr_det.TINY])
    args = ap.parse_args()

    sampled = sample_ids(args.n_images, args.seed)
    print("sampled", len(sampled))

    images = defaultdict(list)
    for subset in ("regular", "hard"):
        for iid in sampled:
            img = load_image(subset, iid)
            if img is None:
                continue
            gt = [bbox_of(q) for q, _ in label_lines(subset, iid)]
            images[subset].append((iid, img, gt))

    summary_lines = ["# M5HisDoc test — text-line detection reliability", "",
                     f"Tag `{args.tag}`, {len(sampled)} IDs/subset, seed {args.seed}, "
                     f"IoU threshold 0.5 (axis-aligned on minAreaRect)", "",
                     "| Model | Subset | images | GT lines | det lines | precision | recall | F1 | images w/ 0 detections | sec/image |",
                     "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]

    for name in args.models:
        out_dir = REPORT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        model, is_paddle = build(name)
        per_model = {}
        for subset in ("regular", "hard"):
            rows = []
            t0 = time.perf_counter()
            for iid, img, gt in images[subset]:
                t1 = time.perf_counter()
                out = model.predict(img) if is_paddle else model(img)
                dt = time.perf_counter() - t1
                det = [bbox_of(b) for b in extract_boxes(out, name)]
                tp, fp, fn = match(det, gt)
                prec = tp / (tp + fp) if tp + fp else 0.0
                rec = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
                rows.append(dict(image_id=iid, gt_lines=len(gt), det_lines=len(det),
                                 tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1,
                                 zero_detections=int(not det), sec=round(dt, 4)))
            elapsed = time.perf_counter() - t0
            with (out_dir / f"detections_{subset}_{args.tag}.jsonl").open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            agg = dict(
                images=len(rows),
                gt_lines=sum(r["gt_lines"] for r in rows),
                det_lines=sum(r["det_lines"] for r in rows),
                tp=sum(r["tp"] for r in rows), fp=sum(r["fp"] for r in rows), fn=sum(r["fn"] for r in rows),
                zero_detection_images=sum(r["zero_detections"] for r in rows),
                sec_per_image=round(elapsed / max(len(rows), 1), 4),
            )
            agg["precision"] = round(agg["tp"] / max(agg["tp"] + agg["fp"], 1), 6)
            agg["recall"] = round(agg["tp"] / max(agg["tp"] + agg["fn"], 1), 6)
            agg["f1"] = round(2 * agg["precision"] * agg["recall"] /
                              max(agg["precision"] + agg["recall"], 1e-9), 6)
            per_model[subset] = agg
            summary_lines.append(f"| {name} | {subset} | {agg['images']} | {agg['gt_lines']} | "
                                 f"{agg['det_lines']} | {agg['precision']:.4f} | {agg['recall']:.4f} | "
                                 f"{agg['f1']:.4f} | {agg['zero_detection_images']} | {agg['sec_per_image']} |")
            print(name, subset, "F1", agg["f1"], "P", agg["precision"], "R", agg["recall"],
                  "zero", agg["zero_detection_images"], "sec/img", agg["sec_per_image"])
        (out_dir / f"det_metrics_{args.tag}.json").write_text(
            json.dumps({"model": name, "tag": args.tag, "seed": args.seed,
                        "sample_ids": sampled, "subsets": per_model},
                       ensure_ascii=False, indent=2), "utf-8")

    (REPORT / f"detection_summary_{args.tag}.md").write_text("\n".join(summary_lines) + "\n", "utf-8")
    print("wrote", REPORT / f"detection_summary_{args.tag}.md")


if __name__ == "__main__":
    main()