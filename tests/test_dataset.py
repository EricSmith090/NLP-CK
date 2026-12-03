# -*- coding: utf-8 -*-
"""Dataset invariants (M1.2): sample gate AND full split.

Verified empirically 2026-12-03:
  - splits 2000 / 1000 / 1000, pairwise intersection = 0
  - sample (seed 42, 20 IDs) -> 1253 lines/subset
  - full test -> 51175 lines/subset  (NOT 62650; 62.65 is the *sample* density)
"""
from ocr_bench.dataset import DATA, label_lines, sample_ids, split_ids


def _count_lines(subset, ids):
    tot = 0
    for iid in ids:
        p = DATA / f"M5HisDoc_{subset}" / "label_textline" / f"{iid}.txt"
        tot += len([l for l in p.read_text("utf-8").splitlines() if l.strip()])
    return tot


def test_split_sizes():
    assert len(split_ids("train")) == 2000
    assert len(split_ids("val")) == 1000
    assert len(split_ids("test")) == 1000


def test_splits_disjoint():
    tr, va, te = set(split_ids("train")), set(split_ids("val")), set(split_ids("test"))
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)


def test_sample_gate_20_ids_1253_lines():
    ids = sample_ids(20, seed=42)
    assert len(ids) == 20
    assert len(set(ids)) == 20
    for subset in ("regular", "hard"):
        assert _count_lines(subset, ids) == 1253


def test_full_test_line_count():
    ids = split_ids("test")
    assert len(ids) == 1000
    for subset in ("regular", "hard"):
        assert _count_lines(subset, ids) == 51175


def test_label_lines_shape():
    ids = sample_ids(20, seed=42)
    pts, text = label_lines("regular", ids[0])[0]
    assert pts.ndim == 2 and pts.shape[1] == 2
    assert isinstance(text, str)