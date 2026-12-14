"""Landmark <-> heatmap conversion."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def gaussian_heatmap(shape, points: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Render landmarks (N,3 voxel coords) as a max-of-Gaussians heatmap with peak 1."""
    hm = np.zeros(shape, dtype=np.float32)
    r = int(np.ceil(3 * sigma))
    for p in np.asarray(points, dtype=float).reshape(-1, 3):
        lo = np.maximum(np.floor(p).astype(int) - r, 0)
        hi = np.minimum(np.floor(p).astype(int) + r + 2, shape)
        if np.any(hi <= lo):
            continue
        grids = np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij")
        d2 = sum((g - c) ** 2 for g, c in zip(grids, p))
        g = np.exp(-d2 / (2 * sigma**2)).astype(np.float32)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        hm[sl] = np.maximum(hm[sl], g)
    return hm


def find_peaks(heatmap: np.ndarray, threshold: float = 0.3, min_distance: int = 4,
               mask: np.ndarray | None = None) -> np.ndarray:
    """Non-maximum suppression, greedy merging of plateau ties, and sub-voxel refinement by
    a per-axis parabola fit on log intensities (exact for a Gaussian peak).

    Returns (N,3) voxel coords sorted superior -> inferior (descending z)."""
    hm = heatmap if mask is None else np.where(mask, heatmap, 0)
    local_max = ndimage.maximum_filter(hm, size=2 * min_distance + 1, mode="constant")
    cand = np.argwhere((hm == local_max) & (hm >= threshold))
    cand = cand[np.argsort(-hm[tuple(cand.T)])]
    kept: list[np.ndarray] = []
    for p in cand:  # greedy NMS removes equal-valued neighbours on plateaus
        if all(np.linalg.norm(p - q) > min_distance for q in kept):
            kept.append(p)
    refined = []
    eps = 1e-6
    for p in kept:
        q = p.astype(float)
        for ax in range(3):
            if 0 < p[ax] < hm.shape[ax] - 1:
                lo, hi = p.copy(), p.copy()
                lo[ax] -= 1
                hi[ax] += 1
                fm, f0, fp = (np.log(max(float(hm[tuple(v)]), eps)) for v in (lo, p, hi))
                denom = fm - 2 * f0 + fp
                if denom < 0:
                    q[ax] += float(np.clip(0.5 * (fm - fp) / denom, -1, 1))
        refined.append(q)
    pts = np.asarray(refined, dtype=np.float32).reshape(-1, 3)
    return pts[np.argsort(-pts[:, 0])] if len(pts) else pts
