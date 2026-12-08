# -*- coding: utf-8 -*-
"""Metrics for M5HisDoc OCR evaluation (M1.8).

Definitions (``N = |GT|`` chars, ``S/D/I`` = substitute/delete/insert counts,
``ED = S + D + I`` Levenshtein distance)::

    EM        = exact_match_rate              (per line, gt == pred)   [report: EM]
    AR        = 1 - NED_GT = (N - S - D - I)/N = 1 - ED/|GT|          [report: AR (=1-NED_GT)]
    CR_paper  = (N - S - D)/N                                         [report: CR]
    NED_paper = ED / max(|P|, |G|)                                    [report: NED]

``AR == 1 - NED_GT`` is an algebraic identity (ED = S+D+I); they are NOT two
metrics. Legacy JSON keys are preserved for backward compatibility:
``exact_match_CR`` -> EM, ``char_accuracy_1_minus_NED`` -> AR.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def align_counts(gt: str, pred: str) -> tuple[int, int, int, int]:
    """Return ``(ed, s, d, i)`` via Levenshtein alignment (gt -> pred)."""
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    s = d = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and gt[i - 1] == pred[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            s += 1
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return dp[n][m], s, d, ins


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def line_metrics(pairs: Iterable[tuple[str, str]]) -> dict:
    """Line-level metrics from ``(gt, pred)`` pairs."""
    n = exact = ed_sum = gt_len = 0
    s_tot = d_tot = i_tot = 0
    ned_paper_sum = 0.0
    for gt, pred in pairs:
        n += 1
        exact += int(gt == pred)
        ed, s, d, ins = align_counts(gt, pred)
        ed_sum += ed
        s_tot += s
        d_tot += d
        i_tot += ins
        gt_len += len(gt)
        denom = max(len(pred), len(gt))
        ned_paper_sum += ed / denom if denom else 0.0
    return {
        "lines": n,
        "exact_match_CR": round(exact / n, 6) if n else 0.0,          # EM (legacy key)
        "CR_wilson95": list(wilson(exact, n)),
        "char_accuracy_1_minus_NED": round(1 - ed_sum / gt_len, 6) if gt_len else 0.0,  # AR (legacy key)
        "NED_GT": round(ed_sum / gt_len, 6) if gt_len else 0.0,
        "CR_paper": round((gt_len - s_tot - d_tot) / gt_len, 6) if gt_len else 0.0,
        "NED_paper": round(ned_paper_sum / n, 6) if n else 0.0,
        "mean_edit_distance_per_line": round(ed_sum / n, 6) if n else 0.0,
        "S": s_tot,
        "D": d_tot,
        "I": i_tot,
        "gt_chars": gt_len,
    }


def page_metrics(rows: list[dict]) -> dict:
    """Page-level metrics. ``rows`` need ``image_id``, ``gt``, ``pred``.

    Concatenates all lines of an image (sorted by line_index) and computes
    ``NED_paper`` at page level = ``ED / max(len)``.
    """
    by_img: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_img[r["image_id"]].append(r)
    n_pages = len(by_img)
    exact_pages = 0
    ed_sum = gt_len = 0
    ned_paper_sum = 0.0
    s_tot = d_tot = i_tot = 0
    for _img, rs in by_img.items():
        rs = sorted(rs, key=lambda r: r.get("line_index", 0))
        gt = "".join(r["gt"] for r in rs)
        pred = "".join(r["pred"] for r in rs)
        ed, s, d, ins = align_counts(gt, pred)
        exact_pages += int(gt == pred)
        ed_sum += ed
        s_tot += s
        d_tot += d
        i_tot += ins
        gt_len += len(gt)
        denom = max(len(pred), len(gt))
        ned_paper_sum += ed / denom if denom else 0.0
    return {
        "pages": n_pages,
        "page_exact_match_rate": round(exact_pages / n_pages, 6) if n_pages else 0.0,
        "char_accuracy_1_minus_NED": round(1 - ed_sum / gt_len, 6) if gt_len else 0.0,  # AR
        "NED_GT": round(ed_sum / gt_len, 6) if gt_len else 0.0,
        "NED_paper": round(ned_paper_sum / n_pages, 6) if n_pages else 0.0,
        "S": s_tot,
        "D": d_tot,
        "I": i_tot,
        "gt_chars": gt_len,
    }


def summarize(rows: list[dict], vocab: set[str]) -> dict:
    """Line-level summary dict (keeps legacy JSON keys, adds paper metrics)."""
    n = len(rows)
    exact = sum(int(r["pred"] == r["gt"]) for r in rows)
    empty = sum(int(not r["pred"]) for r in rows)
    ed = sum(edit_distance(r["gt"], r["pred"]) for r in rows)
    gt_chars = sum(len(r["gt"]) for r in rows)
    oov_lines = sum(any(ch not in vocab for ch in r["gt"]) for r in rows)
    oov_chars = sum(ch not in vocab for r in rows for ch in r["gt"])
    conf = [r["score"] for r in rows]
    base = line_metrics((r["gt"], r["pred"]) for r in rows)
    lo, hi = wilson(exact, n)
    return {
        "lines": n,
        "exact_match_CR": base["exact_match_CR"],                       # EM (legacy key)
        "CR_wilson95": [lo, hi],
        "char_accuracy_1_minus_NED": base["char_accuracy_1_minus_NED"],  # AR (legacy key)
        "NED_GT": base["NED_GT"],
        "CR_paper": base["CR_paper"],
        "NED_paper": base["NED_paper"],
        "mean_edit_distance_per_line": round(ed / n, 6) if n else 0.0,
        "empty_predictions": empty,
        "gt_chars": gt_chars,
        "oov_lines": oov_lines,
        "oov_line_rate": round(oov_lines / n, 6) if n else 0.0,
        "oov_chars": oov_chars,
        "oov_char_rate": round(oov_chars / gt_chars, 6) if gt_chars else 0.0,
        "mean_confidence": round(sum(conf) / n, 6) if n else 0.0,
        "vocab_size": len(vocab),
    }