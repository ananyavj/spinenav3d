"""Tune the landmark-detection settings on the VALIDATION split, then evaluate once on TEST.

The heatmap threshold and the minimum distance between detected vertebrae are chosen by
F1 on validation scans only; the held-out test scans are never used for tuning. Writes
summary.json, per_case.csv, a few overview figures, tuned.json, and final_model.pt (the
checkpoint with the tuned settings stored in its config, ready for predict.py / demos).

    python scripts/tune_and_test.py --ckpt runs/verse_2mm/best.pt --data-dir data/verse \
        --out runs/verse_2mm/eval_test
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinenav.data.heatmaps import find_peaks  # noqa: E402
from spinenav.data.io import load_case  # noqa: E402
from spinenav.evaluation import summarize  # noqa: E402
from spinenav.inference import instance_from_landmarks, keep_large_components, predict_probabilities  # noqa: E402
from spinenav.metrics import assd, dice_score, hd95, match_landmarks  # noqa: E402
from spinenav.utils import get_device, get_split, load_checkpoint  # noqa: E402
from spinenav.viz import overview_figure  # noqa: E402

THRESHOLDS = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
MIN_DISTANCES_MM = [6.0, 8.0, 10.0, 14.0]


def detect(prob, hm, spacing, seg_threshold, thr, min_dist_mm):
    bone = keep_large_components(prob >= seg_threshold, 200)
    near = ndimage.binary_dilation(bone, iterations=3)
    md = max(1, int(round(min_dist_mm / float(np.min(spacing)))))
    return bone, find_peaks(hm, thr, md, mask=near)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-val", type=int, default=10, help="validation scans used for tuning")
    ap.add_argument("--n-test", type=int, default=None, help="limit the test scans (default: all)")
    ap.add_argument("--figures", type=int, default=4)
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    dev = get_device()
    if dev.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 1)
    model, cfg = load_checkpoint(args.ckpt, dev)
    inf, patch = cfg["inference"], tuple(cfg["data"]["patch_size"])
    tta = not args.no_tta and dev.type != "cpu"
    os.makedirs(args.out, exist_ok=True)
    print(f"device={dev}  tta={tta}", flush=True)

    # ---------------------------------------------------------------- 1) tune on validation
    t0 = time.time()
    val = []
    for f in get_split(args.data_dir, "val")[: args.n_val]:
        c = load_case(f)
        prob, hm = predict_probabilities(model, c["image"], patch, inf["overlap"], tta)
        val.append((c, prob, hm))
        print(".", end="", flush=True)
    print(f"  {len(val)} validation scans in {time.time() - t0:.0f}s", flush=True)
    results = []
    for thr in THRESHOLDS:
        for md in MIN_DISTANCES_MM:
            tp = npred = ngt = 0
            errs = []
            for c, prob, hm in val:
                _, lms = detect(prob, hm, c["spacing"], inf["threshold"], thr, md)
                m = match_landmarks(lms, c["centroids"], c["spacing"], inf["match_dist_mm"])
                tp, npred, ngt = tp + m["tp"], npred + m["tp"] + m["fp"], ngt + m["tp"] + m["fn"]
                errs.extend(m["errors_mm"].tolist())
            f1 = 2 * tp / (npred + ngt) if npred + ngt else 0.0
            err = float(np.mean(errs)) if errs else float("nan")
            results.append({"threshold": thr, "min_distance_mm": md, "f1": f1, "found": tp, "of": ngt,
                            "false": npred - tp, "mean_err_mm": err})
            print(f"threshold {thr:.2f}  min distance {md:4.1f} mm  ->  F1 {f1:.3f}  "
                  f"(found {tp}/{ngt}, false {npred - tp}, err {err:.2f} mm)", flush=True)
    best = max(results, key=lambda r: (r["f1"], -r["mean_err_mm"]))
    print(f"BEST on validation: threshold {best['threshold']}, min distance {best['min_distance_mm']} mm "
          f"(F1 {best['f1']:.3f})", flush=True)
    json.dump({"best": best, "grid": results}, open(os.path.join(args.out, "tuned.json"), "w"), indent=2)
    del val

    # save a ready-to-use model with the tuned settings baked into its config
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck["config"]["inference"].update(hm_threshold=best["threshold"], min_distance_mm=best["min_distance_mm"])
    torch.save(ck, os.path.join(os.path.dirname(args.ckpt), "final_model.pt"))

    # ---------------------------------------------------------------- 2) test once
    files = get_split(args.data_dir, "test")[: args.n_test]
    rows = []
    for i, f in enumerate(files):
        c = load_case(f)
        prob, hm = predict_probabilities(model, c["image"], patch, inf["overlap"], tta)
        bone, lms = detect(prob, hm, c["spacing"], inf["threshold"], best["threshold"], best["min_distance_mm"])
        gt = c["label"] > 0
        m = match_landmarks(lms, c["centroids"], c["spacing"], inf["match_dist_mm"])
        r = {"case": c["case_id"], "dice": dice_score(bone, gt), "hd95_mm": hd95(bone, gt, c["spacing"]),
             "assd_mm": assd(bone, gt, c["spacing"]), "n_gt": len(c["centroids"]), "n_pred": len(lms),
             "lm_precision": m["precision"], "lm_recall": m["recall"], "lm_f1": m["f1"],
             "lm_mean_err_mm": m["mean_error_mm"], "lm_errors_mm": m["errors_mm"]}
        rows.append(r)
        print(f"{i + 1}/{len(files)} {r['case']}: dice {r['dice']:.3f}  found {m['tp']}/{r['n_gt']}  "
              f"err {r['lm_mean_err_mm']:.2f} mm", flush=True)
        if i < args.figures:
            inst = instance_from_landmarks(bone, lms, c["spacing"])
            overview_figure(c["image"], c["spacing"], c["label"], inst, c["centroids"], lms,
                            path=os.path.join(args.out, f"{r['case']}.png"),
                            title=f"{r['case']}  Dice {r['dice']:.3f}  landmark err {r['lm_mean_err_mm']:.1f} mm")
    s = summarize(rows)
    s.update(tuned_hm_threshold=best["threshold"], tuned_min_distance_mm=best["min_distance_mm"],
             n_test_of_total=f"{len(files)} of {len(get_split(args.data_dir, 'test'))}")
    json.dump(s, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    with open(os.path.join(args.out, "per_case.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, [k for k in rows[0] if k != "lm_errors_mm"], extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
