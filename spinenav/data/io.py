"""Medical image I/O: NIfTI, DICOM series and the preprocessed `.npz` case format.

All loaders return arrays in (z, y, x) order with z->Superior, y->Anterior, x->Right
so that downstream code never has to think about orientation again.
"""
from __future__ import annotations

import glob
import os
import warnings
from typing import Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- NIfTI
def load_nifti(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load a NIfTI file, reorient to canonical RAS+ and return (array[z,y,x], spacing[z,y,x])."""
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(path))
    data = np.asanyarray(img.dataobj)
    spacing = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)
    # nibabel arrays are (x, y, z) in RAS -> transpose to (z, y, x)
    return np.ascontiguousarray(data.transpose(2, 1, 0)), spacing[::-1].copy()


def save_nifti(array: np.ndarray, spacing, path: str) -> None:
    """Save a (z, y, x) array as RAS NIfTI with a diagonal affine."""
    import nibabel as nib

    sz, sy, sx = [float(s) for s in spacing]
    affine = np.diag([sx, sy, sz, 1.0])
    nib.save(nib.Nifti1Image(np.ascontiguousarray(array.transpose(2, 1, 0)), affine), path)


# --------------------------------------------------------------------------- DICOM
def load_dicom_series(folder: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load an axial CT DICOM series from a folder into Hounsfield units.

    Slices are sorted by ImagePositionPatient. DICOM is LPS (rows -> Posterior,
    columns -> Left), so rows and columns are flipped to get (z, y, x) RAS.
    """
    import pydicom

    files = [f for f in glob.glob(os.path.join(folder, "*")) if os.path.isfile(f)]
    slices = []
    for f in files:
        try:
            ds = pydicom.dcmread(f)
        except Exception:  # non-DICOM file in folder
            continue
        if hasattr(ds, "ImagePositionPatient") and hasattr(ds, "PixelData"):
            slices.append(ds)
    if not slices:
        raise FileNotFoundError(f"No DICOM image slices found in {folder}")

    iop = np.asarray(slices[0].ImageOrientationPatient, dtype=float)
    if not np.allclose(np.abs(iop), [1, 0, 0, 0, 1, 0], atol=1e-3):
        warnings.warn("Non-axial or oblique series; orientation handling assumes axial slices.")

    slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    vol = np.stack(
        [
            s.pixel_array.astype(np.float32) * float(getattr(s, "RescaleSlope", 1))
            + float(getattr(s, "RescaleIntercept", 0))
            for s in slices
        ]
    )
    z_pos = np.array([float(s.ImagePositionPatient[2]) for s in slices])
    dz = float(np.median(np.diff(z_pos))) if len(z_pos) > 1 else float(slices[0].SliceThickness)
    row_sp, col_sp = [float(v) for v in slices[0].PixelSpacing]
    vol = vol[:, ::-1, ::-1]  # LPS rows/cols -> anterior/right increasing
    return np.ascontiguousarray(vol), np.array([abs(dz), row_sp, col_sp])


# --------------------------------------------------------------------------- npz cases
def save_case(path: str, image: np.ndarray, label: np.ndarray, centroids: np.ndarray, spacing,
              case_id: Optional[str] = None) -> None:
    """Preprocessed case: HU image (float32), instance label (uint8, 0=bg, k=vertebra k),
    centroids (N,3) voxel coords, spacing (3,) mm."""
    np.savez_compressed(
        path,
        image=image.astype(np.float32),
        label=label.astype(np.uint8),
        centroids=np.asarray(centroids, dtype=np.float32).reshape(-1, 3),
        spacing=np.asarray(spacing, dtype=np.float32),
        case_id=np.array(case_id or os.path.splitext(os.path.basename(path))[0]),
    )


def load_case(path: str) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {
            "image": d["image"].astype(np.float32),
            "label": d["label"],
            "centroids": d["centroids"].astype(np.float32),
            "spacing": d["spacing"].astype(np.float64),
            "case_id": str(d["case_id"]) if "case_id" in d else os.path.basename(path),
        }


def load_any(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load an input volume (HU) from .npz case, NIfTI file, or DICOM folder."""
    if os.path.isdir(path):
        return load_dicom_series(path)
    if path.endswith(".npz"):
        c = load_case(path)
        return c["image"], c["spacing"]
    if path.endswith((".nii", ".nii.gz")):
        img, sp = load_nifti(path)
        return img.astype(np.float32), sp
    raise ValueError(f"Unsupported input: {path}")
