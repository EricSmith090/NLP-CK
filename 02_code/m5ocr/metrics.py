# -*- coding: utf-8 -*-
"""Character-level AR / CR as in the Guideline and M5HisDoc Table 4.

For every line the prediction is aligned with the label by Levenshtein distance,
giving substitutions S, deletions D and insertions I. Counts are summed over the
whole subset, then::

    AR = 100 * (1 - (S + D + I) / N)        CR = 100 * (1 - (S + D) / N)

where N is the number of label characters. The only normalisation is removing
whitespace from the prediction (labels contain none); it is applied to every model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_WS = re.compile(r"\s+")


def normalize(text: str, strip_spaces: bool = True) -> str:
    return _WS.sub("", text) if strip_spaces else text


def align_counts(gt: str, pred: str) -> tuple[int, int, int]:
    """Return (S, D, I) of a minimum edit-distance alignment gt -> pred."""
    if gt == pred:
        return 0, 0, 0
    n, m = len(gt), len(pred)
    if n == 0:
        return 0, 0, m
    if m == 0:
        return 0, n, 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        gi = gt[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j - 1] + (gi != pred[j - 1]), prev[j] + 1, row[j - 1] + 1)
    s = d = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (gt[i - 1] != pred[j - 1]):
            s += gt[i - 1] != pred[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return s, d, ins


@dataclass
class Score:
    lines: int = 0
    N: int = 0
    S: int = 0
    D: int = 0
    I: int = 0
    exact: int = 0
    empty_pred: int = 0
    per_line: list = field(default_factory=list)

    def add(self, gt: str, pred: str, keep: bool = False) -> None:
        s, d, i = align_counts(gt, pred)
        self.lines += 1
        self.N += len(gt)
        self.S += s
        self.D += d
        self.I += i
        self.exact += gt == pred
        self.empty_pred += not pred
        if keep:
            self.per_line.append((s, d, i, len(gt)))

    @property
    def AR(self) -> float:
        return 100.0 * (1 - (self.S + self.D + self.I) / self.N) if self.N else 0.0

    @property
    def CR(self) -> float:
        return 100.0 * (1 - (self.S + self.D) / self.N) if self.N else 0.0

    def as_dict(self) -> dict:
        return {"lines": self.lines, "N": self.N, "S": self.S, "D": self.D, "I": self.I,
                "AR": round(self.AR, 4), "CR": round(self.CR, 4),
                "line_acc": round(100.0 * self.exact / self.lines, 4) if self.lines else 0.0,
                "empty_pred": self.empty_pred}


def score_pairs(pairs, strip_spaces: bool = True) -> Score:
    sc = Score()
    for gt, pred in pairs:
        sc.add(gt, normalize(pred, strip_spaces))
    return sc
