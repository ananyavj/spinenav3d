"""Digitally Reconstructed Radiographs (DRRs) with a cone-beam C-arm model.

A DRR simulates an X-ray / fluoroscopy image from CT by integrating linear attenuation
along rays from an X-ray source to every detector pixel (Beer-Lambert law). DRRs are the
basis of 2D/3D registration for surgical navigation and of synthetic training data for
X-ray landmark detection (labels come for free by projecting 3D landmarks).

World frame (mm), components ordered (z, y, x) like the volumes: the isocentre is the CT
volume centre, the source sits anterior at y=+SOD and the detector posterior at
y=-(SID-SOD). Detector rows follow z (superior up), columns follow x.

Patient pose = [rz, ry, rx] degrees (rotation about the z/SI, y/AP and x/LR axes) +
[tz, ty, tx] mm translation, applied as  world = R @ (p - centre) + t.
A C-arm orbital (LAO/RAO) angle corresponds to `rz`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

MU_WATER = 0.02  # 1/mm at ~70 keV


@dataclass
class CArmGeometry:
    sid: float = 1000.0          # source-to-detector distance (mm)
    sod: float = 650.0           # source-to-isocentre distance (mm)
    det_shape: tuple = (128, 128)  # (rows=z, cols=x)
    pixel_mm: float = 2.4
    n_samples: int = 128         # samples along each ray

    def downsample(self, f: int) -> "CArmGeometry":
        return CArmGeometry(self.sid, self.sod, (self.det_shape[0] // f, self.det_shape[1] // f),
                            self.pixel_mm * f, max(32, self.n_samples // f))


def _axis_rot(angle_deg: float, axis: int) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [k for k in range(3) if k != axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def pose_to_matrix(pose) -> tuple[np.ndarray, np.ndarray]:
    pose = np.asarray(pose, dtype=float)
    R = _axis_rot(pose[0], 0) @ _axis_rot(pose[1], 1) @ _axis_rot(pose[2], 2)
    return R, pose[3:6]


def hu_to_mu(hu: np.ndarray) -> np.ndarray:
    return np.clip(MU_WATER * (1.0 + hu / 1000.0), 0, None).astype(np.float32)


def render_drr(hu: np.ndarray, spacing, pose=(0, 0, 0, 0, 0, 0), geom: CArmGeometry = CArmGeometry(),
               mu: np.ndarray | None = None) -> np.ndarray:
    """Return the line-integral image  sum(mu * dl)  (rows=z, cols=x). Bone is bright.
    Pass a precomputed `mu` (hu_to_mu) when rendering many poses."""
    mu = hu_to_mu(hu) if mu is None else mu
    sp = np.asarray(spacing, dtype=float)
    centre = (np.asarray(mu.shape) - 1) / 2
    R, t = pose_to_matrix(pose)

    nv, nu = geom.det_shape
    v = (np.arange(nv) - (nv - 1) / 2) * geom.pixel_mm
    u = (np.arange(nu) - (nu - 1) / 2) * geom.pixel_mm
    V, U = np.meshgrid(v, u, indexing="ij")
    det = np.stack([V, np.full_like(V, -(geom.sid - geom.sod)), U], -1)      # (nv,nu,3)
    src = np.array([0.0, geom.sod, 0.0])
    d = det - src
    ray_len = np.linalg.norm(d, axis=-1)

    r = 0.5 * np.linalg.norm(np.asarray(mu.shape) * sp) + np.linalg.norm(t)
    ts = np.linspace((geom.sod - r) / geom.sid, (geom.sod + r) / geom.sid, geom.n_samples)
    pts = src + ts[None, None, :, None] * d[:, :, None, :]                   # (nv,nu,n,3)
    p_vol = (pts - t) @ R                                                    # R^T (pts - t)
    idx = p_vol / sp + centre
    vals = ndimage.map_coordinates(mu, idx.reshape(-1, 3).T, order=1, mode="constant", cval=0.0)
    step = ray_len * (ts[1] - ts[0])
    return (vals.reshape(nv, nu, -1).sum(-1) * step).astype(np.float32)


def project_points(points_vox: np.ndarray, shape, spacing, pose=(0, 0, 0, 0, 0, 0),
                   geom: CArmGeometry = CArmGeometry()) -> np.ndarray:
    """Project 3D voxel coordinates (N,3) to detector pixel coordinates (N,2) = (row, col)."""
    sp = np.asarray(spacing, dtype=float)
    centre = (np.asarray(shape) - 1) / 2
    R, t = pose_to_matrix(pose)
    w = (np.asarray(points_vox, dtype=float).reshape(-1, 3) - centre) * sp @ R.T + t
    mag = geom.sid / (geom.sod - w[:, 1])
    nv, nu = geom.det_shape
    rows = w[:, 0] * mag / geom.pixel_mm + (nv - 1) / 2
    cols = w[:, 2] * mag / geom.pixel_mm + (nu - 1) / 2
    return np.stack([rows, cols], 1)


def transform_points_mm(points_vox: np.ndarray, shape, spacing, pose) -> np.ndarray:
    """Voxel coords -> world mm under `pose` (used for target registration error)."""
    sp = np.asarray(spacing, dtype=float)
    centre = (np.asarray(shape) - 1) / 2
    R, t = pose_to_matrix(pose)
    return (np.asarray(points_vox, dtype=float).reshape(-1, 3) - centre) * sp @ R.T + t


def to_xray(line_integral: np.ndarray, gamma: float = 1.5) -> np.ndarray:
    """Display version of a line-integral image in [0,1] (bone bright), windowed on the
    patient (not on the surrounding air) like a fluoroscopy auto-exposure."""
    body = line_integral[line_integral > 0.05 * line_integral.max()]
    lo, hi = np.percentile(body, [2, 99.8]) if body.size else (0.0, 1.0)
    img = np.clip((line_integral - lo) / (hi - lo + 1e-8), 0, 1)
    return (img**gamma).astype(np.float32)
