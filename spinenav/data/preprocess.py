"""Intensity normalisation and isotropic resampling."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

HU_MIN, HU_MAX = -1000.0, 1500.0


def normalize_ct(hu: np.ndarray, hu_min: float = HU_MIN, hu_max: float = HU_MAX) -> np.ndarray:
    """Clip to a bone-friendly HU window and scale so that air=-1, water=0, ~cortical bone=1."""
    return (np.clip(hu, hu_min, hu_max) / 1000.0).astype(np.float32)


def resample_volume(vol: np.ndarray, spacing, new_spacing, order: int = 1) -> np.ndarray:
    """Resample to `new_spacing`. Use order=1 for images and order=0 for label maps."""
    spacing = np.asarray(spacing, dtype=float)
    new_spacing = np.broadcast_to(np.asarray(new_spacing, dtype=float), (3,))
    zoom = spacing / new_spacing
    if np.allclose(zoom, 1.0):
        return vol
    return ndimage.zoom(vol, zoom, order=order, mode="nearest", grid_mode=False)


def resample_points(points: np.ndarray, old_shape, new_shape) -> np.ndarray:
    """Map voxel coordinates between two resampled grids (scipy zoom with grid_mode=False
    maps corner voxel centres onto each other)."""
    old = np.asarray(old_shape, dtype=float) - 1
    new = np.asarray(new_shape, dtype=float) - 1
    return np.asarray(points, dtype=float) * (new / np.maximum(old, 1))


def instance_centroids(label: np.ndarray, spacing=None):
    """Centre of mass of every positive label. Returns (ids, centroids[N,3] voxel)."""
    ids = [int(i) for i in np.unique(label) if i > 0]
    if not ids:
        return np.zeros(0, int), np.zeros((0, 3), np.float32)
    cms = ndimage.center_of_mass(np.ones_like(label), label, ids)
    return np.array(ids), np.asarray(cms, dtype=np.float32)
