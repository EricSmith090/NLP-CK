# -*- coding: utf-8 -*-
"""Pixel-budget batch sampler for PaddleOCR ``MultiScaleDataSet`` with ``ds_width`` (plan section 4 item 5).

PP-OCRv6's own recipe squeezes every line to width 320 (``MultiScaleSampler``),
which destroys long M5HisDoc lines. Here lines are sorted by aspect ratio, each
batch gets one height from ``heights`` and the width of its widest member
(capped at ``max_w``), and the number of images is limited so that
``n * height * width <= budget`` (and ``n <= max_bs``). Neighbouring lines have
similar ratios, so padding stays small, and long lines still fit in 8 GB.

Every epoch the ratio order is jittered and the batch order shuffled, so batches
are not identical between epochs.

Yields what ``MultiScaleDataSet.__getitem__`` expects: ``(w, h, pos, ratio)``
where ``pos`` indexes ``dataset.wh_ratio_sort``.
"""
from __future__ import annotations

import numpy as np
from paddle.io import Sampler


class BudgetSampler(Sampler):
    def __init__(self, data_source, budget=460800, max_bs=96, heights=(32, 48, 64), max_w=2048,
                 jitter=0.1, seed=None, is_training=True, min_ratio=1.0, **_ignored):
        if not getattr(data_source, "ds_width", False):
            raise ValueError("BudgetSampler needs MultiScaleDataSet with ds_width: true")
        self.ratio_sorted = np.asarray(data_source.wh_ratio)[data_source.wh_ratio_sort]
        self.budget = int(budget)
        self.max_bs = int(max_bs)
        self.heights = [int(h) for h in heights]
        self.max_w = int(max_w)
        # padded width >= h * min_ratio. PaddleX pads every line to width >= 320 at height
        # 48 when predicting, so min_ratio = 320/48 trains short lines with the same padding
        # (plan v2.1, change 7 / P2.5). 1.0 = the P2.0 behaviour.
        self.min_ratio = float(min_ratio)
        self.jitter = float(jitter)
        self.seed = 1024 if seed is None else int(seed)
        self.is_training = is_training
        self.epoch = 0
        self.batches = self._build(0)

    def _build(self, epoch: int) -> list[list[tuple]]:
        rng = np.random.default_rng(self.seed + epoch)
        n = len(self.ratio_sorted)
        key = self.ratio_sorted * (1 + rng.uniform(-self.jitter, self.jitter, n)) if self.is_training \
            else self.ratio_sorted
        order = np.argsort(key, kind="stable")
        batches, i = [], 0
        while i < n:
            h = int(rng.choice(self.heights)) if self.is_training else 48
            # the dataset uses width = h * round(ratio): cap at an integer ratio so width <= max_w
            cap_ratio = float(self.max_w // h)
            members, max_r = [], 0.0
            floor = min(max(self.min_ratio, 1.0), cap_ratio)
            while i < n and len(members) < self.max_bs:
                r = min(float(self.ratio_sorted[order[i]]), cap_ratio)
                r_new = max(max_r, r, floor)
                w = h * max(1, int(round(r_new)))
                if members and (len(members) + 1) * h * w > self.budget:
                    break
                members.append(int(order[i]))
                max_r = r_new
                i += 1
            batches.append([(h * max(1, int(round(max_r))), h, pos, max_r) for pos in members])
        if self.is_training:
            rng.shuffle(batches)
        return batches

    def set_epoch(self, epoch: int) -> None:
        # PaddleOCR's program.train() calls set_epoch(0) at every epoch for its
        # DistributedBatchSampler; we keep our own counter so batches change per epoch.
        pass

    def __iter__(self):
        if self.epoch > 0:
            self.batches = self._build(self.epoch)
        self.epoch += 1
        yield from self.batches

    def __len__(self) -> int:
        return len(self.batches)
