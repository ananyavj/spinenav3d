"""Convert the VerSe'19/'20 spine CT dataset (https://github.com/anjany/verse) into the
SpineNav3D .npz format: canonical RAS orientation, isotropic resampling, HU image,
vertebra instance labels and per-vertebra centroids.

Centroids are computed as the centre of mass of each vertebra label after resampling,
which avoids depending on the slightly different centroid-JSON conventions between
VerSe releases.

    python scripts/prepare_verse.py --root /path/to/verse20 --out data/verse --spacing 2.0

Expected layout (default VerSe'20): <root>/**/rawdata/<sub>/*_ct.nii.gz and
<root>/**/derivatives/<sub>/*_seg-vert_msk.nii.gz
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinenav.data.io import load_nifti, save_case  # noqa: E402
from spinenav.data.preprocess import instance_centroids, resample_volume  # noqa: E402
from spinenav.utils import make_split  # noqa: E402


def find_pairs(root):
    pairs = []
    for ct in sorted(glob.glob(os.path.join(root, "**", "*_ct.nii.gz"), recursive=True)):
        stem = os.path.basename(ct).replace("_ct.nii.gz", "")
        msk = glob.glob(os.path.join(root, "**", f"{stem}*seg-vert_msk.nii.gz"), recursive=True)
        if msk:
            pairs.append((stem, ct, msk[0]))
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
    print(f"found {len(pairs)} CT/mask pairs")
    split = {"train": [], "val": [], "test": []}
    for stem, ct_path, msk_path in tqdm(pairs):
        out_name = f"{stem}.npz"
        low = ct_path.lower()
        part = "test" if "test" in low else ("val" if "validation" in low else "train")
        if os.path.exists(os.path.join(args.out, out_name)):
            split[part].append(out_name)
            continue
        ct, sp = load_nifti(ct_path)
        msk, sp_m = load_nifti(msk_path)
        assert ct.shape == msk.shape, f"shape mismatch for {stem}"
        ct = resample_volume(ct.astype(np.float32), sp, args.spacing, order=1)
        msk = resample_volume(msk.astype(np.uint8), sp, args.spacing, order=0)
        ids, cents = instance_centroids(msk)
        if not len(ids):
            continue
        # relabel to 1..N ordered superior -> inferior (VerSe ids: 1=C1 ... 24=L5, 25=L6, 28=T13)
        order = np.argsort(-cents[:, 0])
        inst = np.zeros_like(msk)
        for new, k in enumerate(order, start=1):
            inst[msk == ids[k]] = new
        save_case(os.path.join(args.out, out_name), ct, inst, cents[order], (args.spacing,) * 3, stem)
        split[part].append(out_name)
    if all(split.values()):  # official VerSe training / validation / test folders found
        with open(os.path.join(args.out, "split.json"), "w") as f:
            json.dump({k: sorted(v) for k, v in split.items()}, f, indent=2)
        print({k: len(v) for k, v in split.items()}, "(official VerSe split)")
    else:
        print({k: len(v) for k, v in make_split(args.out).items()}, "(random split)")


if __name__ == "__main__":
    main()
