# -*- coding: utf-8 -*-
"""Build the extended recognition dictionary (M2.2) and verify OOV (M2.3).

Target dict = char_dict (16151) union ``#`` = 16152 (RC-D: ``#`` occurs in the
data and in the v6 dict but is missing from char_dict).

The CTC head size is ``len(dict) + 2`` (blank prepended + space appended by
``BaseRecLabelDecode`` with ``use_space_char=True``); verified at M2.2a:
``1 + 18708 + 1 = 18710`` for the base model. So ``new_head = 16152 + 2 = 16154``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(ROOT / "src"))

from ocr_bench.dataset import DATA, sample_ids, label_lines  # noqa: E402

CHAR_DICT = DATA / "char_dict.txt"
OUT_DICT = ROOT / "configs" / "dict_extended.txt"
EXTRA = "#"


def build() -> list[str]:
    base = CHAR_DICT.read_text("utf-8").splitlines()
    assert EXTRA not in base, "char_dict already contains '#'; reconcile"
    extended = base + [EXTRA]
    OUT_DICT.write_text("\n".join(extended) + "\n", "utf-8")
    return extended


def oov(extended: list[str], n_images: int, seed: int) -> dict:
    vocab = set(extended)
    ids = sample_ids(n_images, seed)
    oov_lines = oov_chars = total_chars = lines = 0
    for subset in ("regular", "hard"):
        for iid in ids:
            for _pts, text in label_lines(subset, iid):
                lines += 1
                total_chars += len(text)
                bad = [c for c in text if c not in vocab]
                oov_chars += len(bad)
                oov_lines += int(bool(bad))
    return dict(lines=lines, oov_lines=oov_lines, oov_chars=oov_chars,
                total_chars=total_chars,
                oov_line_rate=round(oov_lines / lines, 6) if lines else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-images", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    extended = build()
    head = len(extended) + 2
    print(f"dict: {len(extended)} chars (-> {OUT_DICT})")
    print(f"new_head = len(dict) + 2 = {head}")
    stats = oov(extended, args.n_images, args.seed)
    print("OOV on sample:", stats)
    assert stats["oov_lines"] == 0, "extended dict must cover all sample GT (OOV=0)"
    print("OOV = 0  -> OK (M2.3). NOTE: OOV=0 is a condition, NOT evidence of improvement.")


if __name__ == "__main__":
    main()