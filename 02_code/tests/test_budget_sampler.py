# -*- coding: utf-8 -*-
"""BudgetSampler: every batch respects the pixel budget and every sample is used once per epoch."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m5ocr.budget_sampler import BudgetSampler  # noqa: E402


def _fake_dataset(n=5000, seed=0):
    r = np.random.default_rng(seed).lognormal(np.log(7.6), 0.6, n).clip(0.5, 88)
    return SimpleNamespace(ds_width=True, wh_ratio=r, wh_ratio_sort=np.argsort(r))


def test_budget_and_coverage():
    ds = _fake_dataset()
    s = BudgetSampler(ds, budget=460800, max_bs=96, heights=(32, 48, 64), max_w=2048)
    for _epoch in range(2):
        seen = []
        for batch in s:
            w, h = batch[0][0], batch[0][1]
            assert all(b[0] == w and b[1] == h for b in batch)
            assert w <= 2048 and h in (32, 48, 64)
            assert len(batch) <= 96
            assert len(batch) == 1 or len(batch) * w * h <= 460800
            # no member is wider than the batch (beyond the 2048 cap)
            ratios = ds.wh_ratio[ds.wh_ratio_sort[[b[2] for b in batch]]]
            assert np.all(np.minimum(ratios, 2048 // h) <= w / h + 0.5)
            seen += [b[2] for b in batch]
        assert sorted(seen) == list(range(len(ds.wh_ratio)))


def test_min_ratio_pads_short_lines():
    ds = _fake_dataset()
    s = BudgetSampler(ds, budget=460800, min_ratio=320 / 48)
    widths = [batch[0][0] / batch[0][1] for batch in s]
    assert min(widths) >= 7            # round(6.67) = 7: short lines padded like PaddleX does
    seen = sorted(b[2] for batch in s for b in batch)
    assert seen == list(range(len(ds.wh_ratio)))
    for batch in s:
        assert len(batch) == 1 or len(batch) * batch[0][0] * batch[0][1] <= 460800


def test_epochs_differ():
    s = BudgetSampler(_fake_dataset(), budget=460800)
    e1 = [tuple(b[2] for b in batch) for batch in s]
    e2 = [tuple(b[2] for b in batch) for batch in s]
    assert e1 != e2
