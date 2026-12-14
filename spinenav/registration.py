"""Intensity-based 2D/3D registration: find the patient pose that makes a DRR of the
pre-operative CT match an intra-operative X-ray (here: a simulated one).

This is the core of fluoroscopy-guided surgical navigation: once the CT is registered to
the X-ray, everything planned in 3D (screw trajectories, landmarks, meshes) can be overlaid
on the live 2D image.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage, optimize

from .drr import CArmGeometry, hu_to_mu, project_points, render_drr, transform_points_mm


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = (a - a.mean()) / (a.std() + 1e-8)
    b = (b - b.mean()) / (b.std() + 1e-8)
    return float((a * b).mean())


def gradient_ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Mean NCC of the image gradients along both axes: robust to global intensity
    differences between real X-ray and DRR and focuses on bone edges."""
    return 0.5 * sum(ncc(ndimage.sobel(a, ax), ndimage.sobel(b, ax)) for ax in (0, 1))


def _block_mean(img: np.ndarray, f: int) -> np.ndarray:
    h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
    return img[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))


def register_2d3d(target: np.ndarray, hu: np.ndarray, spacing, init_pose, geom: CArmGeometry,
                  similarity: str = "gncc", rot_search: float = 30.0, z_starts=(-20.0, 0.0, 20.0),
                  n_rot_candidates: int = 3, maxiter: int = 3000) -> dict:
    """Coarse-to-fine, multi-start 2D/3D registration.

    1. Coarse level (detector /2): grid search over the C-arm orbital angle; the best
       `n_rot_candidates` angles x `z_starts` cranio-caudal offsets seed Powell runs
       (multi-start avoids the classic "off by one vertebra" local optimum).
    2. Fine level (full `geom` resolution): Powell refinement of the best coarse pose.

    `target` must be rendered/acquired with `geom`. Poses are [rz, ry, rx] deg + [tz, ty, tx] mm.
    """
    sim = gradient_ncc if similarity == "gncc" else ncc
    mu = hu_to_mu(hu)
    init = np.asarray(init_pose, dtype=float)
    n_eval = 0
    coarse_geom, coarse_target = geom.downsample(2), _block_mean(target, 2)

    def make_cost(g, tgt):
        def cost(p):
            nonlocal n_eval
            n_eval += 1
            return -sim(render_drr(hu, spacing, p, g, mu=mu), tgt)
        return cost

    def powell(cost, x0, scale, maxfev):
        return optimize.minimize(cost, x0, method="Powell",
                                 options={"xtol": 0.05, "ftol": 1e-5, "maxfev": maxfev,
                                          "direc": np.diag(scale).astype(float)})

    t0 = time.time()
    coarse = make_cost(coarse_geom, coarse_target)
    angles = init[0] + np.arange(-rot_search, rot_search + 1e-6, 5.0)
    scores = []
    for a in angles:
        p = init.copy()
        p[0] = a
        scores.append(coarse(p))
    best_angles = angles[np.argsort(scores)[:n_rot_candidates]]

    best = None
    for a in best_angles:
        for dz in z_starts:
            p0 = init.copy()
            p0[0], p0[3] = a, init[3] + dz
            r = powell(coarse, p0, [4, 4, 4, 8, 8, 8], maxiter // 4)
            if best is None or r.fun < best.fun:
                best = r
    fine = powell(make_cost(geom, target), best.x, [1, 1, 1, 2, 2, 2], maxiter)
    return {"pose": fine.x, "similarity": -fine.fun, "n_eval": n_eval, "seconds": time.time() - t0}


def registration_errors(points_vox: np.ndarray, shape, spacing, true_pose, est_pose,
                        geom: CArmGeometry) -> dict:
    """mTRE: mean 3D target registration error (mm) over landmarks.
    mPD: mean 2D projection distance on the detector, expressed in mm at the isocentre."""
    a = transform_points_mm(points_vox, shape, spacing, true_pose)
    b = transform_points_mm(points_vox, shape, spacing, est_pose)
    pa = project_points(points_vox, shape, spacing, true_pose, geom)
    pb = project_points(points_vox, shape, spacing, est_pose, geom)
    mag = geom.sid / geom.sod
    return {"mTRE_mm": float(np.linalg.norm(a - b, axis=1).mean()),
            "mPD_mm": float(np.linalg.norm(pa - pb, axis=1).mean() * geom.pixel_mm / mag)}
