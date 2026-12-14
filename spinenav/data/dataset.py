"""Patch-based training dataset and GPU-friendly batch augmentation."""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .heatmaps import gaussian_heatmap
from .io import load_case
from .preprocess import normalize_ct


class SpinePatchDataset(Dataset):
    """Samples random 3D patches; `fg_prob` of them are centred on bone voxels.

    Each item: image (1,D,H,W) normalised CT, seg (D,H,W) long {0,1},
    heatmap (1,D,H,W) landmark Gaussians.
    """

    def __init__(self, files: Sequence[str], patch_size=(64, 64, 64), sigma: float = 2.0,
                 fg_prob: float = 0.7, samples_per_volume: int = 8, seed: int = 0,
                 cache_size: int | None = None):
        self.files = list(files)
        self.patch = np.asarray(patch_size, dtype=int)
        self.sigma = sigma
        self.fg_prob = fg_prob
        self.spv = samples_per_volume
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.cache_size = cache_size
        self._cache: OrderedDict[int, dict] = OrderedDict()

    def __len__(self):
        # With a bounded cache, indices walk volume by volume (see _volume_of) so a small
        # LRU cache is enough; the length is large so one "epoch" spans many passes.
        n = len(self.files) * self.spv
        return n if self.cache_size is None else n * 1000

    def _volume_of(self, idx: int) -> int:
        if self.cache_size is None:
            return idx // self.spv
        n = len(self.files)
        epoch, k = divmod(idx // self.spv, n)
        return int(np.random.default_rng(self.seed + epoch).permutation(n)[k])

    def _get(self, i: int) -> dict:
        if i in self._cache:
            self._cache.move_to_end(i)
        else:
            c = load_case(self.files[i])
            img = normalize_ct(c["image"])
            seg = (c["label"] > 0).astype(np.uint8)
            hm = gaussian_heatmap(img.shape, c["centroids"], self.sigma)
            # pad volumes smaller than the patch
            pad = [(0, max(0, p - s)) for p, s in zip(self.patch, img.shape)]
            if any(p[1] for p in pad):
                img = np.pad(img, pad, constant_values=-1.0)
                seg, hm = np.pad(seg, pad), np.pad(hm, pad)
            fg = np.argwhere(seg > 0)
            self._cache[i] = {"img": img, "seg": seg, "hm": hm, "fg": fg}
            if self.cache_size is not None and len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return self._cache[i]

    def __getitem__(self, idx):
        v = self._get(self._volume_of(idx))
        shape = np.asarray(v["img"].shape)
        if len(v["fg"]) and self.rng.random() < self.fg_prob:
            centre = v["fg"][self.rng.integers(len(v["fg"]))]
            start = centre - self.patch // 2 + self.rng.integers(-8, 9, size=3)
        else:
            start = self.rng.integers(0, shape - self.patch + 1)
        start = np.clip(start, 0, shape - self.patch)
        sl = tuple(slice(s, s + p) for s, p in zip(start, self.patch))
        return {
            "image": torch.from_numpy(v["img"][sl][None].copy()),
            "seg": torch.from_numpy(v["seg"][sl].astype(np.int64)),
            "heatmap": torch.from_numpy(v["hm"][sl][None].copy()),
        }


def _rotation(ax: float, ay: float, az: float) -> torch.Tensor:
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


@torch.no_grad()
def augment_batch(batch: dict, max_rot_deg: float = 12.0, scale=(0.9, 1.1), p_flip: float = 0.5,
                  generator: torch.Generator | None = None) -> dict:
    """Random affine (rotation+scale), left-right flip, intensity scale/shift/gamma and noise.

    Geometric transforms are applied identically to image (trilinear), seg (nearest) and
    heatmap (trilinear) with `grid_sample`, so this runs on GPU at negligible cost.
    """
    g = generator
    img, seg, hm = batch["image"], batch["seg"], batch["heatmap"]
    B = img.shape[0]
    thetas = []
    for _ in range(B):
        a = (torch.rand(3, generator=g) * 2 - 1) * math.radians(max_rot_deg)
        s = float(torch.empty(1).uniform_(*scale, generator=g))
        m = _rotation(*a.tolist()) / s
        if torch.rand(1, generator=g) < p_flip:          # flip x (left-right)
            m = m @ torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
        thetas.append(torch.cat([m, torch.zeros(3, 1)], 1))
    theta = torch.stack(thetas).to(img)
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    img = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
    hm = F.grid_sample(hm, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    seg = F.grid_sample(seg[:, None].float(), grid, mode="nearest", padding_mode="zeros",
                        align_corners=False)[:, 0].long()

    # intensity: works in normalised space where air=-1
    shift = (torch.rand(B, 1, 1, 1, 1, generator=g) - 0.5).to(img) * 0.1
    mult = 1 + (torch.rand(B, 1, 1, 1, 1, generator=g) - 0.5).to(img) * 0.2
    gamma = torch.exp((torch.rand(B, 1, 1, 1, 1, generator=g) - 0.5).to(img) * 0.4)
    x = (img + 1) / 2.5                                     # -> roughly [0,1]
    x = x.clamp(min=0) ** gamma
    img = (x * 2.5 - 1) * mult + shift
    img = img + torch.randn(img.shape, generator=g).to(img) * 0.02
    return {"image": img, "seg": seg, "heatmap": hm}
