"""Run the trained model on a CT volume (NIfTI file, DICOM folder or .npz case).

Writes to --out:
    bone_seg.nii.gz, vertebra_instances.nii.gz  (in the resampled canonical space)
    landmarks.json                               (voxel + mm coordinates, superior->inferior)
    meshes/vertebra_XX.stl, meshes/spine.stl     (3D models for planning / printing / AR)
    overview.png, mesh.png

    python scripts/predict.py --ckpt runs/synthetic_baseline/best.pt --input data/synthetic/phantom_000.npz --out outputs/demo
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinenav.data.io import load_any, save_nifti  # noqa: E402
from spinenav.data.preprocess import resample_volume  # noqa: E402
from spinenav.inference import postprocess, predict_probabilities  # noqa: E402
from spinenav.reconstruct import mask_to_mesh, mesh_stats, save_stl  # noqa: E402
from spinenav.utils import get_device, load_checkpoint  # noqa: E402
from spinenav.viz import mesh_figure, overview_figure  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="outputs/prediction")
    ap.add_argument("--spacing", type=float, default=None, help="resample to this isotropic spacing "
                    "(default: the spacing the model was trained at, 2 mm)")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    dev = get_device()
    model, cfg = load_checkpoint(args.ckpt, dev)
    os.makedirs(os.path.join(args.out, "meshes"), exist_ok=True)

    hu, sp = load_any(args.input)
    target = args.spacing or cfg.get("spacing_mm", 2.0)
    if not np.allclose(sp, target):
        hu = resample_volume(hu, sp, target, order=1)
        sp = np.array([target] * 3)
    inf = cfg["inference"]
    with torch.inference_mode():
        prob, hm = predict_probabilities(model, hu, tuple(cfg["data"]["patch_size"]), inf["overlap"],
                                         not args.no_tta)
    pp = postprocess(prob, hm, sp, inf["threshold"], inf["hm_threshold"], inf["min_distance_mm"])

    save_nifti(pp["bone"].astype(np.uint8), sp, os.path.join(args.out, "bone_seg.nii.gz"))
    save_nifti(pp["instances"], sp, os.path.join(args.out, "vertebra_instances.nii.gz"))

    meshes, report = [], []
    for k in range(1, int(pp["instances"].max()) + 1):
        v, f = mask_to_mesh(pp["instances"] == k, sp)
        if len(f):
            save_stl(os.path.join(args.out, "meshes", f"vertebra_{k:02d}.stl"), v, f)
            meshes.append((v, f))
            report.append({"vertebra": k, **mesh_stats(v, f)})
    v, f = mask_to_mesh(pp["bone"], sp)
    save_stl(os.path.join(args.out, "meshes", "spine.stl"), v, f)

    lms = [{"index": i + 1, "voxel_zyx": p.astype(float).round(2).tolist(), "mm_zyx": (p.astype(float) * sp).round(2).tolist(),
            "heatmap_peak": float(hm[tuple(np.round(p).astype(int))])} for i, p in enumerate(pp["landmarks"])]
    with open(os.path.join(args.out, "landmarks.json"), "w") as fh:
        json.dump({"spacing_mm": sp.tolist(), "landmarks": lms, "meshes": report}, fh, indent=2)

    overview_figure(hu, sp, pred_inst=pp["instances"], pred_pts=pp["landmarks"],
                    path=os.path.join(args.out, "overview.png"))
    mesh_figure(meshes, os.path.join(args.out, "mesh.png"))
    print(f"{len(lms)} vertebrae detected, bone volume {pp['bone'].sum() * np.prod(sp) / 1000:.1f} mL -> {args.out}")


if __name__ == "__main__":
    main()
