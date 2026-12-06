# -*- coding: utf-8 -*-
"""Build the fine-tuning start point for the M5HisDoc dictionary (plan section 4 items 1-2).

Takes the official ``PP-OCRv6_medium_rec_pretrained.pdparams`` (dictionary of 18,708
characters) and resizes every class-dependent tensor to the M5HisDoc dictionary
(16,151 characters of char_dict.txt + ``#`` = 16,152):

* CTC head  ``head.ctc_head.fc.{weight,bias}``      : blank + dict + space  -> 16,154
* NRTR head ``head.gtc_head.embedding...weight``,
            ``head.gtc_head.tgt_word_prj.weight``   : 4 specials + dict + space + 1 -> 16,158

Characters already in the PP-OCRv6 dictionary keep their trained rows (copy);
new characters get rows drawn from N(mean, std) of the old rows. With
``--random-head`` every class row is drawn that way (ablation P2.1).

    python 02_code/remap_head.py                       # -> outputs/pretrained/m5_init.pdparams
    python 02_code/remap_head.py --random-head --out outputs/pretrained/m5_init_random
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m5ocr import dataset as ds  # noqa: E402

REPO = ds.REPO
CFG = REPO / "02_code" / "configs"
OLD_DICT = REPO / "third_party" / "PaddleOCR" / "ppocr" / "utils" / "dict" / "ppocrv6_dict.txt"
PRETRAINED = REPO / "outputs" / "pretrained" / "PP-OCRv6_medium_rec_pretrained.pdparams"
CTC_SPECIAL_HEAD = 1   # blank
NRTR_SPECIAL_HEAD = 4  # blank, <unk>, <s>, </s>


def write_m5_dict(path: Path) -> list[str]:
    chars = ds.char_dict()
    if "#" not in chars:
        chars.append("#")
    assert len(chars) == len(set(chars)), "duplicate characters in dictionary"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chars) + "\n", "utf-8")
    return chars


def class_map(new_chars: list[str], old_index: dict[str, int], n_head: int,
              old_total: int, new_total: int, random_head: bool) -> np.ndarray:
    """new class index -> old class index (or -1 = random). Layout: specials, dict, space, [extra]."""
    m = np.full(new_total, -1, dtype=np.int64)
    if random_head:
        return m
    m[:n_head] = np.arange(n_head)                                  # special tokens
    for i, c in enumerate(new_chars):
        if c in old_index:
            m[n_head + i] = n_head + old_index[c]
    n_old_dict = len(old_index)
    m[n_head + len(new_chars)] = n_head + n_old_dict                # space
    for k in range(n_head + len(new_chars) + 1, new_total):         # trailing extra rows
        m[k] = old_total - (new_total - k)
    return m


def remap(arr: np.ndarray, mapping: np.ndarray, axis: int, rng: np.random.Generator) -> np.ndarray:
    a = np.moveaxis(arr, axis, 0)
    mean, std = a.mean(0), a.std(0)
    out = rng.normal(mean, std, size=(len(mapping),) + a.shape[1:]).astype(a.dtype)
    known = mapping >= 0
    out[known] = a[mapping[known]]
    return np.moveaxis(out, 0, axis)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", type=Path, default=PRETRAINED)
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "pretrained" / "m5_init")
    ap.add_argument("--random-head", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import paddle
    paddle.set_device("cpu")

    new_chars = write_m5_dict(CFG / "dict_m5.txt")
    old_chars = OLD_DICT.read_text("utf-8").splitlines()
    old_index = {c: i for i, c in enumerate(old_chars)}
    known = sum(c in old_index for c in new_chars)
    print(f"M5 dict {len(new_chars)} chars, {known} already in PP-OCRv6 dict ({len(old_chars)}), "
          f"{len(new_chars) - known} new")

    sd = paddle.load(str(a.pretrained))
    sd = {k: v.numpy() for k, v in sd.items()}
    rng = np.random.default_rng(a.seed)
    ctc_new = CTC_SPECIAL_HEAD + len(new_chars) + 1
    nrtr_new = NRTR_SPECIAL_HEAD + len(new_chars) + 1 + 1
    plan = {  # name: (class axis, special-token count, new size)
        "head.ctc_head.fc.weight": (1, CTC_SPECIAL_HEAD, ctc_new),
        "head.ctc_head.fc.bias": (0, CTC_SPECIAL_HEAD, ctc_new),
        "head.gtc_head.embedding.embedding.weight": (0, NRTR_SPECIAL_HEAD, nrtr_new),
        "head.gtc_head.tgt_word_prj.weight": (1, NRTR_SPECIAL_HEAD, nrtr_new),
    }
    for name, (axis, n_head, new_total) in plan.items():
        old = sd[name]
        m = class_map(new_chars, old_index, n_head, old.shape[axis], new_total, a.random_head)
        sd[name] = remap(old, m, axis, rng)
        print(f"{name}: {list(old.shape)} -> {list(sd[name].shape)}, copied {int((m >= 0).sum())} rows")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    out_file = a.out.with_suffix(".pdparams")
    paddle.save({k: paddle.to_tensor(v) for k, v in sd.items()}, str(out_file))
    digest = hashlib.sha256(out_file.read_bytes()).hexdigest()
    print(f"saved {out_file} sha256 {digest}")


if __name__ == "__main__":
    main()
