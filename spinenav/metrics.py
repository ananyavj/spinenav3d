"""Evaluation metrics used in spine-segmentation / landmark challenges (e.g. VerSe)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt = pred.astype(bool), gt.astype(bool)
    s = pred.sum() + gt.sum()
    return 1.0 if s == 0 else float(2 * (pred & gt).sum() / s)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, structure=np.ones((3, 3, 3)), border_value=0)


def surface_distances(pred: np.ndarray, gt: np.ndarray, spacing) -> np.ndarray:
    """Symmetric surface distances in mm."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    sp, sg = _surface(pred), _surface(gt)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return np.concatenate([dt_g[sp], dt_p[sg]])


def hd95(pred: np.ndarray, gt: np.ndarray, spacing) -> float:
    """95th percentile Hausdorff distance (mm). Returns inf if exactly one mask is empty."""
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float("inf")
    return float(np.percentile(surface_distances(pred, gt, spacing), 95))


def assd(pred: np.ndarray, gt: np.ndarray, spacing) -> float:
    """Average symmetric surface distance (mm)."""
    if not pred.any() or not gt.any():
        return 0.0 if (not pred.any() and not gt.any()) else float("inf")
    return float(surface_distances(pred, gt, spacing).mean())


def match_landmarks(pred_vox: np.ndarray, gt_vox: np.ndarray, spacing, max_dist_mm: float = 20.0) -> dict:
    """Hungarian matching of predicted to GT landmarks in mm.

    A prediction within `max_dist_mm` of its matched GT landmark is a true positive
    (VerSe uses 20 mm for its identification rate)."""
    sp = np.asarray(spacing, dtype=float)
    p = np.asarray(pred_vox, dtype=float).reshape(-1, 3) * sp
    g = np.asarray(gt_vox, dtype=float).reshape(-1, 3) * sp
    if len(p) == 0 or len(g) == 0:
        return {"tp": 0, "fp": len(p), "fn": len(g), "errors_mm": np.zeros(0),
                "precision": 0.0 if len(p) else 1.0, "recall": 0.0 if len(g) else 1.0,
                "f1": 0.0, "mean_error_mm": float("nan")}
    d = np.linalg.norm(p[:, None] - g[None], axis=-1)
    # pairs beyond the limit get a prohibitive cost, so the assignment maximises the number of
    # valid matches first (an uncapped total-distance optimum can trade a valid match away)
    r, c = linear_sum_assignment(np.where(d <= max_dist_mm, d, 1e6 + d))
    ok = d[r, c] <= max_dist_mm
    errors = d[r, c][ok]
    tp = int(ok.sum())
    prec, rec = tp / len(p), tp / len(g)
    f1 = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
    return {"tp": tp, "fp": len(p) - tp, "fn": len(g) - tp, "errors_mm": errors,
            "precision": prec, "recall": rec, "f1": f1,
            "mean_error_mm": float(errors.mean()) if tp else float("nan")}
