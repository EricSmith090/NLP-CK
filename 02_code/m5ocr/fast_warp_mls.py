# -*- coding: utf-8 -*-
"""Vectorised drop-in for PaddleOCR's ``WarpMLS`` (TIA augmentation, plan section 4 item 6).

The original computes the moving-least-squares displacement on a 100-px grid with
Python loops and then fills every grid cell with numpy. On Windows Paddle loads
data in a single process, so that loop becomes the training bottleneck. This
version computes the same grid displacement for all grid nodes at once, expands it
bilinearly to every pixel and samples the source with ``cv2.remap`` (bilinear,
replicated border = the original's clipping). Results match the original up to
interpolation rounding.
"""
from __future__ import annotations

import cv2
import numpy as np


class FastWarpMLS:
    def __init__(self, src, src_pts, dst_pts, dst_w, dst_h, trans_ratio=1.0):
        self.src = src
        self.src_pts = np.asarray(src_pts, dtype=np.float64)
        self.dst_pts = np.asarray(dst_pts, dtype=np.float64)
        self.dst_w = int(dst_w)
        self.dst_h = int(dst_h)
        self.trans_ratio = trans_ratio
        self.grid_size = 100

    def generate(self):
        return self.gen_img(*self.calc_delta())

    def _nodes(self, size: int) -> np.ndarray:
        nodes = list(range(0, size, self.grid_size))
        if nodes[-1] != size - 1:
            nodes.append(size - 1)
        return np.asarray(nodes, dtype=np.float64)

    def calc_delta(self):
        xs, ys = self._nodes(self.dst_w), self._nodes(self.dst_h)
        if len(self.dst_pts) < 2:
            return xs, ys, np.zeros((len(ys), len(xs))), np.zeros((len(ys), len(xs)))
        gx, gy = np.meshgrid(xs, ys)                       # (ny, nx)
        v = np.stack([gx, gy], -1).reshape(-1, 1, 2)       # (G, 1, 2)
        p = self.dst_pts[None]                             # (1, K, 2)
        q = self.src_pts[None]
        diff = v - p                                       # (G, K, 2)
        d2 = (diff ** 2).sum(-1)
        hit = d2 == 0
        w = 1.0 / np.where(hit, 1.0, d2)
        w = np.where(hit, 0.0, w)
        sw = w.sum(1, keepdims=True)
        pstar = (w[..., None] * p).sum(1) / sw             # (G, 2)
        qstar = (w[..., None] * q).sum(1) / sw
        phat = p - pstar[:, None]                          # (G, K, 2)
        miu = (w * (phat ** 2).sum(-1)).sum(1)             # (G,)
        cur = v[:, 0] - pstar                              # (G, 2)
        cur_j = np.stack([-cur[:, 1], cur[:, 0]], -1)
        phat_j = np.stack([-phat[..., 1], phat[..., 0]], -1)
        dot = lambda a, b: (a * b).sum(-1)                 # noqa: E731
        a = dot(phat, cur[:, None])                        # (G, K)
        b = dot(phat_j, cur[:, None])
        c = dot(phat, cur_j[:, None])
        e = dot(phat_j, cur_j[:, None])
        nx = (a * q[..., 0] - b * q[..., 1]) * w / miu[:, None]
        ny = (-c * q[..., 0] + e * q[..., 1]) * w / miu[:, None]
        new = np.stack([nx.sum(1), ny.sum(1)], -1) + qstar
        any_hit = hit.any(1)
        if any_hit.any():
            new[any_hit] = self.src_pts[hit[any_hit].argmax(1)]
        delta = new - v[:, 0]
        shape = (len(ys), len(xs))
        return xs, ys, delta[:, 0].reshape(shape), delta[:, 1].reshape(shape)

    def gen_img(self, xs, ys, rdx, rdy):
        src_h, src_w = self.src.shape[:2]
        px = np.arange(self.dst_w, dtype=np.float64)
        py = np.arange(self.dst_h, dtype=np.float64)
        # separable bilinear expansion of the node displacements to every pixel
        dx = np.stack([np.interp(px, xs, r) for r in rdx])          # (ny, W)
        dy = np.stack([np.interp(px, xs, r) for r in rdy])
        dx = np.stack([np.interp(py, ys, dx[:, k]) for k in range(self.dst_w)], 1)  # (H, W)
        dy = np.stack([np.interp(py, ys, dy[:, k]) for k in range(self.dst_w)], 1)
        map_x = (px[None, :] + dx * self.trans_ratio).astype(np.float32)
        map_y = (py[:, None] + dy * self.trans_ratio).astype(np.float32)
        np.clip(map_x, 0, src_w - 1, out=map_x)
        np.clip(map_y, 0, src_h - 1, out=map_y)
        return cv2.remap(self.src, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
