from __future__ import annotations

import glob
import json
import os
import random

import numpy as np
import torch
import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_split(data_dir: str, split: str) -> list[str]:
    """Files for `split` from data_dir/split.json ({"train": [...], "val": [...], "test": [...]})."""
    with open(os.path.join(data_dir, "split.json")) as f:
        names = json.load(f)[split]
    return [os.path.join(data_dir, n) for n in names]


def make_split(data_dir: str, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 0) -> dict:
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(data_dir, "*.npz")))
    rng = np.random.default_rng(seed)
    rng.shuffle(files)
    n_val, n_test = max(1, int(len(files) * val_frac)), max(1, int(len(files) * test_frac))
    split = {"val": sorted(files[:n_val]), "test": sorted(files[n_val:n_val + n_test]),
             "train": sorted(files[n_val + n_test:])}
    with open(os.path.join(data_dir, "split.json"), "w") as f:
        json.dump(split, f, indent=2)
    return split


def build_model(cfg: dict):
    from .models.unet3d import SpineNet3D

    m = cfg["model"]
    return SpineNet3D(in_channels=1, n_classes=2, base=m.get("base", 16), depth=m.get("depth", 4),
                      dropout=m.get("dropout", 0.0))


def load_checkpoint(path: str, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["config"]
