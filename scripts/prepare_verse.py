"""Convert the VerSe'19/'20 spine CT dataset (https://github.com/anjany/verse) into the
SpineNav3D .npz format: canonical RAS orientation, isotropic resampling, HU image,
vertebra instance labels and per-vertebra centroids.

Memory-safe: volumes are read in their stored integer type (no float64 copy), reoriented
with views, and resampled one axis at a time, shrinking first, so even very long
whole-spine CTs fit easily in Colab's 12 GB of RAM. One failing case is logged and
skipped instead of stopping the run. Finished cases are skipped on re-runs.

Centroids are computed as the centre of mass of each vertebra label after resampling,
which avoids depending on the slightly different centroid-JSON conventions between
VerSe releases.

    python scripts/prepare_verse.py --root /path/to/verse20 --out data/verse --spacing 2.0
"""
import argparse
import gc
import glob
import json
import os
import sys
import traceback

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinenav.data.io import save_case  # noqa: E402
from spinenav.data.preprocess import instance_centroids  # noqa: E402
from spinenav.utils import make_split  # noqa: E402


def load_nifti_lowmem(path):
    """Return (array[z,y,x] in RAS, spacing[z,y,x], scale) without a float64 copy.
    The array keeps its stored dtype; `scale` = (slope, intercept) to apply later."""
    import nibabel as nib
    from nibabel import orientations as ort

    img = nib.load(path)
    raw = np.asanyarray(img.dataobj.get_unscaled()) if hasattr(img.dataobj, "get_unscaled") \
        else np.asanyarray(img.dataobj)
    slope = float(getattr(img.dataobj, "slope", 1.0) or 1.0)
    inter = float(getattr(img.dataobj, "inter", 0.0) or 0.0)
    cur = ort.io_orientation(img.affine)
    tf = ort.ornt_transform(cur, ort.axcodes2ornt(("R", "A", "S")))
    arr = ort.apply_orientation(raw[..., 0] if raw.ndim == 4 else raw, tf)   # flips/transposes = views
    aff = img.affine @ ort.inv_ornt_aff(tf, raw.shape[:3])
    sp = np.sqrt((aff[:3, :3] ** 2).sum(0))                                 # (x, y, z) mm
    return arr.transpose(2, 1, 0), sp[::-1].copy(), (slope, inter)


def resample_separable(vol, spacing, new_spacing, order=1):
    """Same grid as scipy.ndimage.zoom(grid_mode=False) but done axis by axis, shrinking
    axes first, so peak memory is about the size of the input."""
    out = vol
    zoom = np.asarray(spacing, float) / float(new_spacing)
    for ax in np.argsort(zoom):
        n_old = out.shape[ax]
        n_new = max(1, int(round(n_old * zoom[ax])))
        if n_new == n_old:
            continue
        pos = np.arange(n_new) * ((n_old - 1) / (n_new - 1)) if n_new > 1 else np.zeros(1)
        if order == 0:
            out = np.take(out, np.rint(pos).astype(np.int64), axis=ax)
        else:
            i0 = np.floor(pos).astype(np.int64)
            i1 = np.minimum(i0 + 1, n_old - 1)
            w = (pos - i0).astype(np.float32)
            shape = [1, 1, 1]
            shape[ax] = n_new
            a = np.take(out, i0, axis=ax).astype(np.float32)
            b = np.take(out, i1, axis=ax).astype(np.float32)
            out = a + (b - a) * w.reshape(shape)
            del a, b
    return np.ascontiguousarray(out)


def find_pairs(root):
    masks = {}
    for m in glob.glob(os.path.join(root, "**", "*seg-vert_msk.nii.gz"), recursive=True):
        masks[os.path.basename(m).replace("_seg-vert_msk.nii.gz", "")] = m
    pairs = []
    for ct in sorted(glob.glob(os.path.join(root, "**", "*_ct.nii.gz"), recursive=True)):
        stem = os.path.basename(ct).replace("_ct.nii.gz", "")
        if stem in masks:
            pairs.append((stem, ct, masks[stem]))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/verse")
    ap.add_argument("--spacing", type=float, default=2.0)
    ap.add_argument("--max-cases", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    pairs = find_pairs(args.root)[: args.max_cases]
    print(f"found {len(pairs)} CT/mask pairs", flush=True)
    split = {"train": [], "val": [], "test": []}
    failed = []
    for stem, ct_path, msk_path in tqdm(pairs, mininterval=5):
        out_name = f"{stem}.npz"
        low = ct_path.lower()
        part = "test" if "test" in low else ("val" if "validation" in low else "train")
        if os.path.exists(os.path.join(args.out, out_name)):
            split[part].append(out_name)
            continue
        try:
            ct, sp, (slope, inter) = load_nifti_lowmem(ct_path)
            ct = resample_separable(ct, sp, args.spacing, order=1) * np.float32(slope) + np.float32(inter)
            msk, sp_m, _ = load_nifti_lowmem(msk_path)
            msk = resample_separable(msk.astype(np.uint8, copy=False), sp_m, args.spacing, order=0)
            if ct.shape != msk.shape:  # rounding can differ by a voxel: crop to common size
                s = tuple(min(a, b) for a, b in zip(ct.shape, msk.shape))
                ct, msk = ct[: s[0], : s[1], : s[2]], msk[: s[0], : s[1], : s[2]]
            ids, cents = instance_centroids(msk)
            if not len(ids):
                continue
            order = np.argsort(-cents[:, 0])      # 1..N ordered superior -> inferior
            inst = np.zeros_like(msk)
            for new, k in enumerate(order, start=1):
                inst[msk == ids[k]] = new
            save_case(os.path.join(args.out, out_name), ct.astype(np.float32), inst, cents[order],
                      (args.spacing,) * 3, stem)
            split[part].append(out_name)
        except Exception as e:  # one bad scan must not stop the whole dataset
            failed.append(stem)
            print(f"\nskipped {stem}: {e}", flush=True)
            traceback.print_exc()
        finally:
            for v in ("ct", "msk", "inst"):
                locals().pop(v, None)
            gc.collect()

    if failed:
        print(f"{len(failed)} case(s) skipped: {failed}")
    if all(split.values()):  # official VerSe training / validation / test folders found
        with open(os.path.join(args.out, "split.json"), "w") as f:
            json.dump({k: sorted(v) for k, v in split.items()}, f, indent=2)
        print({k: len(v) for k, v in split.items()}, "(official VerSe split)")
    else:
        print({k: len(v) for k, v in make_split(args.out).items()}, "(random split)")


if __name__ == "__main__":
    main()
