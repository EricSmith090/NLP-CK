# -*- coding: utf-8 -*-
"""error_analysis: the alignment agrees with metrics.align_counts and rebuilds both strings."""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from error_analysis import align_ops, find_bin, outcome, render_diff, sdi, LEN_BINS  # noqa: E402
from m5ocr.metrics import align_counts  # noqa: E402


def test_align_ops_matches_align_counts():
    rng = random.Random(0)
    for _ in range(2000):
        gt = "".join(rng.choice("天地玄黃宇") for _ in range(rng.randint(0, 12)))
        pred = "".join(rng.choice("天地玄黃宙") for _ in range(rng.randint(0, 12)))
        ops = align_ops(gt, pred)
        assert sdi(ops) == align_counts(gt, pred)
        assert "".join(g for op, g, _ in ops if op != "I") == gt
        assert "".join(p for op, _, p in ops if op != "D") == pred


def test_render_diff():
    assert render_diff(align_ops("天地玄", "天宇玄")) == "天[地→宇]玄"
    assert render_diff(align_ops("天地玄", "天玄")) == "天[-地]玄"
    assert render_diff(align_ops("天玄", "天地玄")) == "天[+地]玄"


def test_outcome_and_bins():
    assert outcome(0, 0) == "both_correct"
    assert outcome(3, 0) == "fixed"
    assert outcome(0, 1) == "regressed"
    assert outcome(3, 1) == "improved"
    assert outcome(2, 2) == "same"
    assert outcome(1, 2) == "worse"
    assert find_bin(5, LEN_BINS) == "1–5"
    assert find_bin(31, LEN_BINS) == "≥31"
