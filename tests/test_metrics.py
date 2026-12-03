# -*- coding: utf-8 -*-
"""Metric correctness (M1.8): EM, AR(=1-NED_GT), CR_paper, NED_paper, page."""
import math

from ocr_bench.metrics import (
    align_counts,
    edit_distance,
    line_metrics,
    page_metrics,
    wilson,
)


def test_edit_distance():
    assert edit_distance("", "") == 0
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("abc", "abd") == 1
    assert edit_distance("abc", "ac") == 1
    assert edit_distance("abc", "abcd") == 1
    assert edit_distance("kitten", "sitting") == 3


def test_align_counts_substitution():
    ed, s, d, i = align_counts("abc", "abd")
    assert (ed, s, d, i) == (1, 1, 0, 0)


def test_align_counts_deletion():
    ed, s, d, i = align_counts("abc", "ac")  # delete 'b'
    assert (ed, s, d, i) == (1, 0, 1, 0)


def test_align_counts_insertion():
    ed, s, d, i = align_counts("abc", "abcd")  # insert 'd'
    assert (ed, s, d, i) == (1, 0, 0, 1)


def test_ar_equals_1_minus_ned_gt():
    pairs = [("abc", "abd"), ("hello", "hallo"), ("xyz", "xyz")]
    m = line_metrics(pairs)
    assert math.isclose(m["char_accuracy_1_minus_NED"], 1 - m["NED_GT"], abs_tol=1e-9)


def test_cr_paper_vs_ar_differ_on_insertion():
    # insertion: CR_paper ignores I, AR does not
    m = line_metrics([("abc", "abcd")])
    assert m["CR_paper"] == 1.0
    assert math.isclose(m["char_accuracy_1_minus_NED"], 1 - 1 / 3, abs_tol=1e-6)


def test_ned_paper_denominator_is_max():
    # gt len 3, pred len 4, ed 1 -> NED_paper = 1/4
    m = line_metrics([("abc", "abcd")])
    assert m["NED_paper"] == 0.25


def test_em_and_exact():
    m = line_metrics([("abc", "abc"), ("abc", "abd")])
    assert m["exact_match_CR"] == 0.5
    assert m["lines"] == 2


def test_wilson_range():
    lo, hi = wilson(5, 10)
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0


def test_page_metrics_concat():
    rows = [
        dict(image_id="img1", line_index=0, gt="ab", pred="ab", score=1.0),
        dict(image_id="img1", line_index=1, gt="cd", pred="cx", score=1.0),
    ]
    p = page_metrics(rows)
    assert p["pages"] == 1
    # concat gt "abcd", pred "abcx": ed 1, max len 4 -> NED 0.25
    assert p["NED_paper"] == 0.25