# -*- coding: utf-8 -*-
"""Score a protocol-A prediction file against the M5HisDoc labels (plan P1.4).

Ground truth is read from the original ``label_textline`` files, never from the
prediction file. The script refuses to score when a sample is missing or extra.

    python 02_code/evaluate_ar.py outputs/pred/val300_official.jsonl --split val --pages 300
    python 02_code/evaluate_ar.py 03_predictions/proposed_method.jsonl --split test \
        --name "PP-OCRv6-M5" --csv 04_results/comparison.csv

AR = 100 * (1 - (S + D + I) / N), summed over every line of a subset (Guideline,
M5HisDoc section 4.2 / Table 4). Whitespace is removed from predictions unless
``--keep-spaces`` is given.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m5ocr import dataset as ds  # noqa: E402
from m5ocr.metrics import Score, normalize  # noqa: E402


def load_preds(path: Path) -> dict[tuple[str, str, int], str]:
    preds: dict[tuple[str, str, int], str] = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["subset"], r["page_id"], int(r["line_id"]))
            if key in preds:
                raise SystemExit(f"{path}:{n}: duplicate sample {key}")
            preds[key] = r.get("pred") or ""
    return preds


def ground_truth(split: str, subsets: list[str], pages: int | None) -> dict[tuple[str, str, int], str]:
    gt = {}
    for s in subsets:
        for pid in ds.split_ids(split)[:pages]:
            for lid, (_poly, text) in enumerate(ds.label_lines(s, pid)):
                gt[(s, pid, lid)] = text
    return gt


def evaluate(preds: dict, gt: dict, strip_spaces: bool = True) -> dict[str, Score]:
    missing = gt.keys() - preds.keys()
    extra = preds.keys() - gt.keys()
    if missing or extra:
        raise SystemExit(f"sample mismatch: {len(missing)} missing (e.g. {sorted(missing)[:3]}), "
                         f"{len(extra)} extra (e.g. {sorted(extra)[:3]})")
    scores: dict[str, Score] = {}
    for key in sorted(gt):
        scores.setdefault(key[0], Score()).add(gt[key], normalize(preds[key], strip_spaces))
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pred", type=Path)
    ap.add_argument("--split", required=True, choices=ds.SPLITS)
    ap.add_argument("--pages", type=int, default=None, help="first N pages of the split")
    ap.add_argument("--subsets", nargs="+", default=["R", "H"])
    ap.add_argument("--keep-spaces", action="store_true", help="do not remove whitespace")
    ap.add_argument("--name", default=None, help="method name for --csv")
    ap.add_argument("--checkpoint", default="", help="checkpoint note for --csv")
    ap.add_argument("--csv", type=Path, default=None, help="append one row to this CSV")
    a = ap.parse_args()

    scores = evaluate(load_preds(a.pred), ground_truth(a.split, a.subsets, a.pages),
                      strip_spaces=not a.keep_spaces)
    for s in a.subsets:
        d = scores[s].as_dict()
        print(f"{s}: AR {d['AR']:.2f}  CR {d['CR']:.2f}  lines {d['lines']}  N {d['N']}  "
              f"S {d['S']} D {d['D']} I {d['I']}  line_acc {d['line_acc']:.2f}  empty {d['empty_pred']}")
    print(json.dumps({s: scores[s].as_dict() for s in a.subsets}))

    if a.csv:
        new = not a.csv.exists()
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["method", "source", "AR_H", "AR_R", "CR_H", "CR_R", "lines_H", "lines_R",
                            "checkpoint"])
            sh, sr = scores.get("H", Score()), scores.get("R", Score())
            w.writerow([a.name or a.pred.stem, "Nhóm tự chạy", f"{sh.AR:.2f}", f"{sr.AR:.2f}",
                        f"{sh.CR:.2f}", f"{sr.CR:.2f}", sh.lines, sr.lines, a.checkpoint])


if __name__ == "__main__":
    main()
