"""Synthetic fluoroscopy + 2D/3D registration demo.

1. Renders a "intra-operative" X-ray (DRR) of a CT at an unknown C-arm pose (+ noise).
2. Projects the 3D vertebra centroids -> free 2D landmark labels (synthetic training data).
3. Recovers the pose by maximising gradient-NCC between DRRs and the X-ray.
4. Reports mTRE / mPD over vertebra centroids and saves a before/after figure.

    python scripts/drr_registration_demo.py --case data/synthetic/phantom_000.npz --trials 5
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinenav.data.io import load_case  # noqa: E402
from spinenav.drr import CArmGeometry, project_points, render_drr, to_xray  # noqa: E402
from spinenav.registration import register_2d3d, registration_errors  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", default="outputs/registration")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    c = load_case(args.case)
    hu, sp, pts = c["image"], c["spacing"], c["centroids"]
    geom = CArmGeometry()                 # 128x128 "fluoroscopy" detector
    reg_geom = geom.downsample(2)         # register at half resolution for speed

    results = []
    for k in range(args.trials):
        true_pose = np.r_[rng.uniform(-30, 30), rng.uniform(-5, 5, 2), rng.uniform(-10, 10, 3)]
        xray = render_drr(hu, sp, true_pose, reg_geom)
        xray = xray + rng.normal(0, 0.02 * xray.std(), xray.shape)       # quantum noise
        init = np.zeros(6)
        before = registration_errors(pts, hu.shape, sp, true_pose, init, geom)
        r = register_2d3d(xray, hu, sp, init, reg_geom)
        after = registration_errors(pts, hu.shape, sp, true_pose, r["pose"], geom)
        res = {"trial": k, "true_pose": true_pose.round(2).tolist(), "est_pose": r["pose"].round(2).tolist(),
               "mTRE_before_mm": before["mTRE_mm"], "mTRE_after_mm": after["mTRE_mm"],
               "mPD_before_mm": before["mPD_mm"], "mPD_after_mm": after["mPD_mm"],
               "n_eval": r["n_eval"], "seconds": r["seconds"]}
        results.append(res)
        print(f"trial {k}: orbital {true_pose[0]:+.1f} deg  mTRE {before['mTRE_mm']:.1f} -> "
              f"{after['mTRE_mm']:.2f} mm   mPD {before['mPD_mm']:.1f} -> {after['mPD_mm']:.2f} mm  "
              f"({r['seconds']:.0f}s, {r['n_eval']} DRRs)")

        if k == 0:  # figure for the first trial at full resolution
            target = to_xray(render_drr(hu, sp, true_pose, geom))
            ini, est = to_xray(render_drr(hu, sp, init, geom)), to_xray(render_drr(hu, sp, r["pose"], geom))
            p_true = project_points(pts, hu.shape, sp, true_pose, geom)
            p_init = project_points(pts, hu.shape, sp, init, geom)
            p_est = project_points(pts, hu.shape, sp, r["pose"], geom)
            fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
            ax[0].imshow(target, cmap="gray", origin="lower")
            ax[0].scatter(p_true[:, 1], p_true[:, 0], c="lime", s=25, label="projected GT centroids")
            ax[0].set_title(f"Simulated X-ray (orbital {true_pose[0]:+.0f}°)")
            ax[0].legend(loc="lower right", fontsize=7)
            for a, img, p, ttl in [(ax[1], ini, p_init, f"Initial pose — mTRE {before['mTRE_mm']:.1f} mm"),
                                   (ax[2], est, p_est, f"Registered — mTRE {after['mTRE_mm']:.2f} mm")]:
                a.imshow(target, cmap="gray", origin="lower")
                edges = np.hypot(*np.gradient(img))
                a.imshow(np.ma.masked_less(edges, np.percentile(edges, 92)), cmap="autumn", origin="lower", alpha=0.7)
                a.scatter(p_true[:, 1], p_true[:, 0], c="lime", s=25)
                a.scatter(p[:, 1], p[:, 0], c="red", marker="x", s=30)
                a.set_title(ttl)
            for a in ax:
                a.axis("off")
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, "registration.png"), dpi=110, bbox_inches="tight")
            plt.close(fig)

    summary = {"mTRE_after_mm_mean": float(np.mean([r["mTRE_after_mm"] for r in results])),
               "mTRE_after_mm_median": float(np.median([r["mTRE_after_mm"] for r in results])),
               "mPD_after_mm_mean": float(np.mean([r["mPD_after_mm"] for r in results])),
               "mTRE_before_mm_mean": float(np.mean([r["mTRE_before_mm"] for r in results])),
               "success_rate_mTRE_lt_2mm": float(np.mean([r["mTRE_after_mm"] < 2 for r in results])),
               "trials": results}
    with open(os.path.join(args.out, "registration_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print({k: v for k, v in summary.items() if k != "trials"})


if __name__ == "__main__":
    main()
