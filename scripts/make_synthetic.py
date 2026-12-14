"""Generate a synthetic CT spine dataset in the preprocessed .npz format.

    python scripts/make_synthetic.py --out data/synthetic --n 40
"""
import argparse
import os
import sys

from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinenav.data.io import save_case  # noqa: E402
from spinenav.data.synthetic import generate_phantom  # noqa: E402
from spinenav.utils import make_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--shape", type=int, nargs=3, default=[80, 80, 80])
    ap.add_argument("--spacing", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for i in tqdm(range(args.n), desc="phantoms"):
        p = generate_phantom(tuple(args.shape), (args.spacing,) * 3, seed=args.seed * 10_000 + i)
        save_case(os.path.join(args.out, f"phantom_{i:03d}.npz"), p["image"], p["label"],
                  p["centroids"], p["spacing"])
    split = make_split(args.out, seed=args.seed)
    print({k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()
