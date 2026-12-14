"""Surface reconstruction: segmentation -> triangle mesh -> STL/OBJ (for 3D printing,
surgical planning software or AR/VR viewers)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import measure


def mask_to_mesh(mask: np.ndarray, spacing, smooth_sigma: float = 0.8, step_size: int = 1):
    """Marching cubes on a lightly smoothed mask. Returns (verts[mm, (z,y,x)], faces)."""
    if not mask.any():
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64)
    vol = np.pad(mask.astype(np.float32), 1)
    if smooth_sigma > 0:
        vol = ndimage.gaussian_filter(vol, smooth_sigma)
    verts, faces, _, _ = measure.marching_cubes(vol, level=0.5, spacing=tuple(float(s) for s in spacing),
                                                step_size=step_size)
    verts -= np.asarray(spacing, dtype=float)  # undo the 1-voxel pad
    return verts.astype(np.float32), faces.astype(np.int64)


def mesh_stats(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Surface area (mm^2) and enclosed volume (mL, divergence theorem)."""
    if len(faces) == 0:
        return {"area_mm2": 0.0, "volume_ml": 0.0, "n_vertices": 0, "n_faces": 0}
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    vol = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0
    return {"area_mm2": float(area), "volume_ml": float(vol / 1000.0),
            "n_vertices": int(len(verts)), "n_faces": int(len(faces))}


def _xyz(verts):  # (z,y,x) -> (x,y,z) for standard viewers
    return verts[:, ::-1]


def save_stl(path: str, verts: np.ndarray, faces: np.ndarray, name: str = "spinenav") -> None:
    """Binary STL writer (no extra dependency)."""
    v = _xyz(verts).astype(np.float32)
    tri = v[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(name.encode()[:80].ljust(80, b"\0"))
        f.write(np.uint32(len(faces)).tobytes())
        f.write(rec.tobytes())


def save_obj(path: str, verts: np.ndarray, faces: np.ndarray) -> None:
    v = _xyz(verts)
    with open(path, "w") as f:
        f.writelines(f"v {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in v)
        f.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)
