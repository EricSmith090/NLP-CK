# -*- coding: utf-8 -*-
"""Reproducibility gate (M1.10).

Re-runs recognition (PP-OCRv6_medium_rec + rapid_v6_rec_small, batch=8) and
detection (PP-OCRv6_medium_det) on 2 images (image_2049, image_2065) and checks
the per-line / per-image outputs match the saved ``*_sample20*.jsonl`` files.

Only batch=8 is valid (RC5): batch != 8 can diverge (ONNX kernels vary by batch).
Exit code 0 = all match, 1 = mismatch (blocker, do NOT proceed to M2).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from env_check import check  # noqa: E402

check()

from ocr_bench.dataset import REPORT, load_image, label_lines, sample_ids  # noqa: E402
from ocr_bench.crop import bbox_of, order_quad, rectify  # noqa: E402
from ocr_models import paddle_det, paddle_rec, rapidocr_det, rapidocr_rec  # noqa: E402

# Repro figures out the batch grouping from the id list. Paddle rec is
# composition-invariant (verified: 2-image re-run matches the 20-image run),
# but RapidOCR small is composition-sensitive, so it must be re-run on the SAME
# 20-image sample it was produced with (true "batch=8 run twice identical").
IDS = ["image_2049", "image_2065"]
SAMPLE = sample_ids(20, seed=42)
BATCH = 8
TAG = "sample20"
DET_TAG = "sample20_paddle"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def collect(ids: list[str]) -> dict[str, list[dict]]:
    data: dict[str, list[dict]] = defaultdict(list)
    for subset in ("regular", "hard"):
        for iid in ids:
            img = load_image(subset, iid)
            if img is None:
                continue
            for idx, (pts, text) in enumerate(label_lines(subset, iid)):
                crop = rectify(img, order_quad(pts))
                if crop.size == 0:
                    continue
                data[subset].append(dict(image_id=iid, line_index=idx, gt=text, crop=crop))
    return data


def check_rec(name: str, run, ids: list[str]) -> bool:
    saved = {}
    for subset in ("regular", "hard"):
        for r in _load_jsonl(REPORT / name / f"predictions_{subset}_{TAG}.jsonl"):
            saved[(subset, r["image_id"], r["line_index"])] = r["pred"]
    data = collect(ids)
    ok = True
    checked = 0
    for subset in ("regular", "hard"):
        rows = data[subset]
        for start in range(0, len(rows), BATCH):
            batch = rows[start:start + BATCH]
            texts, _ = run([r["crop"] for r in batch])
            for i, r in enumerate(batch):
                key = (subset, r["image_id"], r["line_index"])
                new = texts[i] if i < len(texts) else ""
                checked += 1
                if saved.get(key) != new:
                    ok = False
                    print(f"  MISMATCH {key}: saved={saved.get(key)!r} new={new!r}")
    print(f"  {name}: {checked} lines checked -> {'OK' if ok else 'FAIL'}")
    return ok


def check_det(name: str, model, is_paddle: bool, tag: str) -> bool:
    saved = {}
    for subset in ("regular", "hard"):
        for r in _load_jsonl(REPORT / name / f"detections_{subset}_{tag}.jsonl"):
            saved[(subset, r["image_id"])] = r
    ok = True
    checked = 0
    for subset in ("regular", "hard"):
        for iid in IDS:
            img = load_image(subset, iid)
            out = model.predict(img) if is_paddle else model(img)
            if is_paddle:
                det = [bbox_of(b) for b in paddle_det.extract_boxes(out, name)]
            else:
                det = [bbox_of(b) for b in rapidocr_det.extract_boxes(out)]
            gt = [bbox_of(q) for q, _ in label_lines(subset, iid)]
            checked += 1
            s = saved.get((subset, iid))
            if s is None:
                ok = False
                print(f"  MISSING saved det {subset}/{iid}")
                continue
            if (s["gt_lines"], s["det_lines"]) != (len(gt), len(det)):
                ok = False
                print(f"  MISMATCH det {subset}/{iid}: "
                      f"saved=({s['gt_lines']},{s['det_lines']}) new=({len(gt)},{len(det)})")
    print(f"  {name}: {checked} images checked -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> None:
    print(f"reproducibility gate: paddle={IDS} (composition-invariant), "
          f"rapid={len(SAMPLE)} IDs (same composition), batch={BATCH}")
    results = []
    results.append(check_rec("PP-OCRv6_medium_rec", paddle_rec.build("PP-OCRv6_medium_rec"), IDS))
    results.append(check_rec(rapidocr_rec.SMALL, rapidocr_rec.build(rapidocr_rec.SMALL), SAMPLE))
    results.append(check_det("PP-OCRv6_medium_det",
                             paddle_det.build("PP-OCRv6_medium_det"), True, DET_TAG))
    if all(results):
        print("REPRO GATE PASSED")
        sys.exit(0)
    print("REPRO GATE FAILED -> blocker, do NOT proceed to M2")
    sys.exit(1)


if __name__ == "__main__":
    main()