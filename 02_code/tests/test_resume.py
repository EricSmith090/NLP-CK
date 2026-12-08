# -*- coding: utf-8 -*-
"""SkippingBatchSampler: a resumed epoch trains exactly the batches an uninterrupted one would."""
from __future__ import annotations

import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m5ocr.budget_sampler import BudgetSampler  # noqa: E402
from m5ocr.resume import SkippingBatchSampler  # noqa: E402


def _sampler():
    r = np.random.default_rng(0).lognormal(np.log(7.6), 0.6, 3000).clip(0.5, 88)
    return BudgetSampler(SimpleNamespace(ds_width=True, wh_ratio=r, wh_ratio_sort=np.argsort(r)))


def _ids(batches):
    return [tuple(b[2] for b in batch) for batch in batches]


def test_resume_matches_uninterrupted():
    raw = _sampler()
    n0 = len(raw)
    limit = n0 - 1 if platform.system() == "Windows" else n0
    raw_epochs = [_ids(raw) for _ in range(3)]
    assert len({len(e) for e in raw_epochs}) > 1   # batch count really varies per epoch

    full = SkippingBatchSampler(_sampler(), epoch=1, skip=0)
    assert len(full) == n0
    full_epochs = [_ids(full) for _ in range(3)]
    assert full_epochs == [e[:limit] for e in raw_epochs]

    # stopped after 25 batches of epoch 2, resumed in a fresh process
    resumed = SkippingBatchSampler(_sampler(), epoch=2, skip=25)
    assert len(resumed) == n0
    assert _ids(resumed) == full_epochs[1][25:]
    assert resumed.epoch == 2 and resumed.done_in_epoch == 25
    assert _ids(resumed) == full_epochs[2]          # following epochs are unaffected
