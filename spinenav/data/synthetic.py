"""Procedural CT spine phantoms with ground-truth vertebra masks and centroids.

Used for (a) unit tests and CI without downloading data, (b) a fully reproducible
demo, and (c) synthetic pre-training before fine-tuning on real CT (e.g. VerSe).

Each phantom contains: a body outline (soft tissue + subcutaneous fat) in air,
a curved spine (random scoliosis / lordosis), vertebrae made of a body + neural
arch + spinous and transverse processes with a cortical shell and cancellous core,
intervertebral discs, random bright distractors (calcifications / contrast),
partial-volume blur, a smooth bias field and Gaussian noise.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .preprocess import instance_centroids


def _ellipsoid(Z, Y, X, c, r):
    return ((Z - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2 + ((X - c[2]) / r[2]) ** 2 <= 1.0


def generate_phantom(shape=(80, 80, 80), spacing=(2.0, 2.0, 2.0), seed=None,
                     noise_hu=(15.0, 35.0)) -> dict:
    """Return dict(image[HU float32], label[uint8 instances], centroids[N,3 voxel], spacing)."""
    rng = np.random.default_rng(seed)
    shape = tuple(int(s) for s in shape)
    sp = np.asarray(spacing, dtype=float)
    ext = np.asarray(shape) * sp  # field of view in mm
    Z, Y, X = np.meshgrid(*(np.arange(n) * s for n, s in zip(shape, sp)), indexing="ij")

    # ---------------------------------------------------------------- body
    cy, cx = ext[1] / 2 + rng.uniform(-5, 5), ext[2] / 2 + rng.uniform(-5, 5)
    ay, ax = ext[1] * rng.uniform(0.34, 0.42), ext[2] * rng.uniform(0.42, 0.48)
    body_r = ((Y - cy) / ay) ** 2 + ((X - cx) / ax) ** 2
    hu = np.full(shape, -1000.0, dtype=np.float32)
    hu[body_r <= 1.0] = -100.0                                    # subcutaneous fat
    hu[body_r <= rng.uniform(0.70, 0.82)] = rng.uniform(30, 55)   # muscle / organs

    # ---------------------------------------------------------------- spine geometry
    y_spine = cy - ay * rng.uniform(0.05, 0.15)   # posterior (y decreases toward posterior)
    amp_x, per_x, ph_x = rng.uniform(0, 12), rng.uniform(250, 450), rng.uniform(0, 2 * np.pi)
    amp_y, per_y, ph_y = rng.uniform(2, 10), rng.uniform(250, 450), rng.uniform(0, 2 * np.pi)

    def center_at(z):
        return (y_spine + amp_y * np.sin(2 * np.pi * z / per_y + ph_y),
                cx + amp_x * np.sin(2 * np.pi * z / per_x + ph_x))

    label = np.zeros(shape, dtype=np.uint8)
    discs = np.zeros(shape, dtype=bool)
    z = ext[0] - rng.uniform(4, 10)       # start just below the superior border
    k = 0
    while True:
        h = rng.uniform(17, 24)           # vertebral body height (mm)
        d = rng.uniform(4, 7)             # disc height (mm)
        if z - h < 4:
            break
        zc = z - h / 2
        yc, xc = center_at(zc)
        rz, ry, rx = h / 2, rng.uniform(12, 15), rng.uniform(15, 19)
        z_lo, z_hi = max(0, int((zc - h) / sp[0])), min(shape[0], int((zc + h) / sp[0]) + 2)
        sl = slice(z_lo, z_hi)
        Zs, Ys, Xs = Z[sl], Y[sl], X[sl]

        body = _ellipsoid(Zs, Ys, Xs, (zc, yc, xc), (rz, ry, rx))
        arch_c = (zc, yc - ry - 7, xc)
        arch = _ellipsoid(Zs, Ys, Xs, arch_c, (rz * 0.75, 9, rx * 0.85))
        canal = ((Ys - (yc - ry - 6)) / 7.0) ** 2 + ((Xs - xc) / 7.5) ** 2 <= 1.0
        spinous = _ellipsoid(Zs, Ys, Xs, (zc - 2, yc - ry - 22, xc), (rz * 0.55, 10, 3.5))
        transverse = _ellipsoid(Zs, Ys, Xs, (zc, yc - ry - 6, xc), (rz * 0.4, 4, rx * 1.9))
        vert = (body | (arch & ~canal) | spinous | transverse) & (label[sl] == 0)
        if vert.sum() == 0:
            break
        k += 1
        label[sl][vert] = k

        disc_c = (z - h - d / 2, *center_at(z - h - d / 2))
        discs[sl] |= _ellipsoid(Zs, Ys, Xs, disc_c, (d / 2 + 0.5, ry * 0.95, rx * 0.95))
        z = z - h - d

    # ---------------------------------------------------------------- intensities
    bone = label > 0
    core = ndimage.binary_erosion(bone, iterations=1)
    hu[discs & ~bone] = rng.uniform(70, 100)
    hu[bone] = rng.uniform(600, 950)                                   # cortical shell
    cancellous = rng.uniform(150, 300)
    hu[core] = cancellous + rng.normal(0, 40, size=int(core.sum()))   # trabecular texture

    for _ in range(rng.integers(2, 6)):                               # distractors
        c = (rng.uniform(0, ext[0]), cy + rng.uniform(-0.5, 0.6) * ay, cx + rng.uniform(-0.6, 0.6) * ax)
        blob = _ellipsoid(Z, Y, X, c, rng.uniform(2, 5, size=3)) & (body_r <= 0.8) & ~bone
        hu[blob] = rng.uniform(250, 600)

    hu = ndimage.gaussian_filter(hu, sigma=rng.uniform(0.5, 0.9))       # partial volume / PSF
    bias = ndimage.gaussian_filter(rng.normal(0, 1, size=shape), 12)
    bias = bias / (np.abs(bias).max() + 1e-6) * rng.uniform(5, 25)
    hu = hu + bias * (body_r <= 1.0) + rng.normal(0, rng.uniform(*noise_hu), size=shape)

    _, centroids = instance_centroids(label)
    return {
        "image": hu.astype(np.float32),
        "label": label,
        "centroids": centroids,
        "spacing": sp,
    }
