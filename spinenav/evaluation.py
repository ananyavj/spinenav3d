"""Full-volume evaluation shared by training (validation) and scripts/evaluate.py."""
from __future__ import annotations

import numpy as np

from .data.io import load_case
from .inference import postprocess, predict_probabilities
from .metrics import assd, dice_score, hd95, match_landmarks


def evaluate_case(model, case: dict, cfg: dict, return_pred: bool = False) -> dict:
    inf = cfg["inference"]
    patch = tuple(cfg["data"]["patch_size"])
    prob, hm = predict_probabilities(model, case["image"], patch, inf["overlap"], inf["tta"])
    pp = postprocess(prob, hm, case["spacing"], inf["threshold"], inf["hm_threshold"], inf["min_distance_mm"])
    gt = case["label"] > 0
    fast = cfg.get("_fast_val", False)  # training-time validation skips the slow surface metrics
    lm = match_landmarks(pp["landmarks"], case["centroids"], case["spacing"], inf["match_dist_mm"])
    row = {
        "case": case["case_id"],
        "dice": dice_score(pp["bone"], gt),
        "hd95_mm": float("nan") if fast else hd95(pp["bone"], gt, case["spacing"]),
        "assd_mm": float("nan") if fast else assd(pp["bone"], gt, case["spacing"]),
        "n_gt": int(len(case["centroids"])),
        "n_pred": int(len(pp["landmarks"])),
        "lm_precision": lm["precision"],
        "lm_recall": lm["recall"],
        "lm_f1": lm["f1"],
        "lm_mean_err_mm": lm["mean_error_mm"],
        "lm_errors_mm": lm["errors_mm"],
    }
    if return_pred:
        row.update(prob=prob, heatmap=hm, **pp)
    return row


def evaluate_files(model, files, cfg) -> list[dict]:
    return [evaluate_case(model, load_case(f), cfg) for f in files]


def summarize(rows: list[dict]) -> dict:
    errs = np.concatenate([r["lm_errors_mm"] for r in rows]) if rows else np.zeros(0)
    tp = len(errs)
    n_gt = sum(r["n_gt"] for r in rows)
    n_pred = sum(r["n_pred"] for r in rows)
    prec, rec = (tp / n_pred if n_pred else 0.0), (tp / n_gt if n_gt else 0.0)
    return {
        "n_cases": len(rows),
        "dice_mean": float(np.mean([r["dice"] for r in rows])),
        "dice_std": float(np.std([r["dice"] for r in rows])),
        "hd95_mm_mean": float(np.mean([r["hd95_mm"] for r in rows])),
        "assd_mm_mean": float(np.mean([r["assd_mm"] for r in rows])),
        "lm_precision": prec,
        "lm_recall": rec,                       # = identification rate @ match distance
        "lm_f1": 0.0 if tp == 0 else 2 * prec * rec / (prec + rec),
        "lm_err_mm_mean": float(errs.mean()) if tp else float("nan"),
        "lm_err_mm_median": float(np.median(errs)) if tp else float("nan"),
        "lm_err_mm_p95": float(np.percentile(errs, 95)) if tp else float("nan"),
    }
