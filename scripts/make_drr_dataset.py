"""Generate a synthetic 2D X-ray landmark dataset from CT volumes.

For every CT case, renders DRRs at random C-arm poses and projects the 3D vertebra
centroids onto the detector -> (image, 2D landmarks) pairs with perfect labels and zero
annotation cost. Useful for pre-training fluoroscopy landmark detectors (sim-to-real).

    python scripts/make_drr_dataset.py --data-dir data/synthetic --out data/drr --per-case 10
"""
import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinenav.data.io import load_case  # noqa: E402
from spinenav.drr import CArmGeometry, hu_to_mu, project_points, render_drr, to_xray  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/synthetic")
    ap.add_argument("--out", default="data/drr")
    ap.add_argument("--per-case", type=int, default=10)
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--max-orbital", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    geom = CArmGeometry()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.npz")))[: args.max_cases]
    index, montage = [], []
    for f in tqdm(files, desc="cases"):
        c = load_case(f)
        mu = hu_to_mu(c["image"])
        for k in range(args.per_case):
            pose = np.r_[rng.uniform(-args.max_orbital, args.max_orbital), rng.uniform(-8, 8, 2),
                         rng.uniform(-15, 15, 3)]
            li = render_drr(c["image"], c["spacing"], pose, geom, mu=mu)
            img = to_xray(li)
            pts = project_points(c["centroids"], c["image"].shape, c["spacing"], pose, geom)
            name = f"{c['case_id']}_{k:02d}"
            plt.imsave(os.path.join(args.out, name + ".png"), img[::-1], cmap="gray")  # row 0 = top
            pts_img = np.c_[geom.det_shape[0] - 1 - pts[:, 0], pts[:, 1]]  # (row from top, col)
            index.append({"image": name + ".png", "pose": pose.round(3).tolist(),
                          "landmarks_rc": pts_img.round(2).tolist()})
            if len(montage) < 8:
                montage.append((img, pts, pose[0]))
    with open(os.path.join(args.out, "landmarks.json"), "w") as fh:
        json.dump({"geometry": vars(geom), "samples": index}, fh, indent=1)

    fig, axes = plt.subplots(2, 4, figsize=(12, 7.2))
    for a, (img, pts, ang) in zip(axes.ravel(), montage):
        a.imshow(img, cmap="gray", origin="lower")
        a.scatter(pts[:, 1], pts[:, 0], s=14, c="lime")
        a.set_title(f"orbital {ang:+.0f}°", fontsize=9)
        a.axis("off")
    fig.suptitle("Synthetic X-rays (DRRs) with auto-projected vertebra landmarks", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "montage.png"), dpi=100, bbox_inches="tight")
    print(f"{len(index)} images -> {args.out}")


if __name__ == "__main__":
    main()
