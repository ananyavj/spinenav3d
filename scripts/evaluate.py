"""Evaluate a checkpoint on a data split and write per-case + summary metrics.

    python scripts/evaluate.py --ckpt runs/synthetic_baseline/best.pt --split test --figures 2
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinenav.data.io import load_case  # noqa: E402
from spinenav.evaluation import evaluate_case, summarize  # noqa: E402
from spinenav.utils import get_device, get_split, load_checkpoint  # noqa: E402
from spinenav.viz import overview_figure  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--figures", type=int, default=0, help="save overview figures for the first N cases")
    args = ap.parse_args()

    model, cfg = load_checkpoint(args.ckpt, get_device())
    files = get_split(args.data_dir or cfg["data_dir"], args.split)
    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"eval_{args.split}")
    os.makedirs(out, exist_ok=True)

    rows = []
    for i, f in enumerate(files):
        case = load_case(f)
        r = evaluate_case(model, case, cfg, return_pred=i < args.figures)
        if i < args.figures:
            overview_figure(case["image"], case["spacing"], case["label"], r["instances"], case["centroids"],
                            r["landmarks"], path=os.path.join(out, f"{case['case_id']}.png"),
                            title=f"{case['case_id']}  Dice {r['dice']:.3f}  "
                                  f"landmark err {r['lm_mean_err_mm']:.1f} mm")
        rows.append({k: v for k, v in r.items() if not isinstance(v, np.ndarray) or k == "lm_errors_mm"})
        print(f"{r['case']}: dice {r['dice']:.4f}  hd95 {r['hd95_mm']:.2f}  "
              f"lm {r['n_pred']}/{r['n_gt']}  err {r['lm_mean_err_mm']:.2f} mm")

    s = summarize(rows)
    keys = [k for k in rows[0] if k != "lm_errors_mm"]
    with open(os.path.join(out, "per_case.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(s, fh, indent=2)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
