"""Sliding-window inference with Gaussian blending, flip TTA and post-processing
(largest components, landmark NMS, landmark-seeded vertebra instance labelling)."""
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .data.heatmaps import find_peaks
from .data.preprocess import normalize_ct


def _gaussian_importance(patch, sigma_scale: float = 0.125) -> torch.Tensor:
    grids = np.meshgrid(*[np.arange(p) - (p - 1) / 2 for p in patch], indexing="ij")
    g = np.exp(-sum(x**2 / (2 * (p * sigma_scale) ** 2) for x, p in zip(grids, patch)))
    g = g / g.max()
    return torch.from_numpy(np.maximum(g, 1e-3).astype(np.float32))


def _starts(size: int, patch: int, step: int):
    if size <= patch:
        return [0]
    s = list(range(0, size - patch + 1, step))
    if s[-1] != size - patch:
        s.append(size - patch)
    return s


@torch.no_grad()
def sliding_window(model, image: torch.Tensor, patch=(64, 64, 64), overlap: float = 0.5,
                   batch_size: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """image: (1,1,D,H,W). Returns (seg probabilities (C,D,H,W), heatmap (D,H,W))."""
    dev = next(model.parameters()).device
    _, _, D, H, W = image.shape
    pad = [max(0, p - s) for p, s in zip(patch, (D, H, W))]
    if any(pad):
        image = F.pad(image, (0, pad[2], 0, pad[1], 0, pad[0]), value=-1.0)
    _, _, Dp, Hp, Wp = image.shape
    steps = [max(1, int(p * (1 - overlap))) for p in patch]
    coords = list(itertools.product(*[_starts(s, p, st) for s, p, st in zip((Dp, Hp, Wp), patch, steps)]))
    imp = _gaussian_importance(patch).to(dev)
    seg_acc = hm_acc = None
    w_acc = torch.zeros((Dp, Hp, Wp), device=dev)
    for i in range(0, len(coords), batch_size):
        cs = coords[i:i + batch_size]
        x = torch.cat([image[..., z:z + patch[0], y:y + patch[1], w:w + patch[2]] for z, y, w in cs]).to(dev)
        out = model(x)
        probs, hms = out["seg"].softmax(1), out["heatmap"][:, 0]
        if seg_acc is None:
            seg_acc = torch.zeros((probs.shape[1], Dp, Hp, Wp), device=dev)
            hm_acc = torch.zeros((Dp, Hp, Wp), device=dev)
        for (z, y, w), p, h in zip(cs, probs, hms):
            sl = (slice(z, z + patch[0]), slice(y, y + patch[1]), slice(w, w + patch[2]))
            seg_acc[(slice(None),) + sl] += p * imp
            hm_acc[sl] += h * imp
            w_acc[sl] += imp
    seg = (seg_acc / w_acc)[:, :D, :H, :W]
    hm = (hm_acc / w_acc)[:D, :H, :W]
    return seg.cpu(), hm.cpu()


@torch.no_grad()
def predict_probabilities(model, hu: np.ndarray, patch=(64, 64, 64), overlap: float = 0.5,
                          tta: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Normalise a HU volume and return (bone probability, landmark heatmap) as numpy."""
    model.eval()
    x = torch.from_numpy(normalize_ct(hu))[None, None]
    seg, hm = sliding_window(model, x, patch, overlap)
    n = 1
    if tta:  # left-right flip
        s2, h2 = sliding_window(model, x.flip(-1), patch, overlap)
        seg, hm, n = seg + s2.flip(-1), hm + h2.flip(-1), 2
    return (seg[1] / n).numpy(), (hm / n).numpy()


def keep_large_components(mask: np.ndarray, min_voxels: int = 200) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= min_voxels))
    return keep


def instance_from_landmarks(bone: np.ndarray, landmarks: np.ndarray, spacing) -> np.ndarray:
    """Split a binary bone mask into vertebra instances by assigning every bone voxel to
    its nearest detected centroid (a geodesic-free Voronoi partition). Label k = k-th
    landmark ordered superior -> inferior."""
    inst = np.zeros(bone.shape, dtype=np.uint16)
    if len(landmarks) == 0 or not bone.any():
        return inst
    seeds = np.ones(bone.shape, dtype=bool)
    seed_lab = np.zeros(bone.shape, dtype=np.uint16)
    for k, p in enumerate(np.round(landmarks).astype(int), start=1):
        p = np.clip(p, 0, np.asarray(bone.shape) - 1)
        seeds[tuple(p)] = False
        seed_lab[tuple(p)] = k
    _, idx = ndimage.distance_transform_edt(seeds, sampling=spacing, return_indices=True)
    nearest = seed_lab[tuple(idx)]
    inst[bone] = nearest[bone]
    return inst


def postprocess(bone_prob: np.ndarray, heatmap: np.ndarray, spacing, threshold: float = 0.5,
                hm_threshold: float = 0.3, min_distance_mm: float = 10.0, min_voxels: int = 200) -> dict:
    bone = keep_large_components(bone_prob >= threshold, min_voxels)
    near_bone = ndimage.binary_dilation(bone, iterations=3)
    md = max(1, int(round(min_distance_mm / float(np.min(spacing)))))
    landmarks = find_peaks(heatmap, hm_threshold, md, mask=near_bone)
    return {"bone": bone, "landmarks": landmarks,
            "instances": instance_from_landmarks(bone, landmarks, spacing)}
