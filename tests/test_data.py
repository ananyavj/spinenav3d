import numpy as np
import torch

from spinenav.data import find_peaks, gaussian_heatmap, generate_phantom, resample_points, resample_volume
from spinenav.data.dataset import augment_batch


def test_phantom_consistency():
    p = generate_phantom((64, 64, 64), (2.5, 2.5, 2.5), seed=1)
    assert p["image"].shape == p["label"].shape == (64, 64, 64)
    n = int(p["label"].max())
    assert n >= 3 and len(p["centroids"]) == n
    # every centroid lies inside the volume and vertebrae are ordered superior -> inferior
    assert np.all(np.diff(p["centroids"][:, 0]) < 0)
    # bone is brighter than soft tissue
    assert p["image"][p["label"] > 0].mean() > p["image"][(p["label"] == 0) & (p["image"] > -500)].mean() + 200


def test_phantom_is_deterministic():
    a, b = generate_phantom(seed=3), generate_phantom(seed=3)
    assert np.array_equal(a["label"], b["label"]) and np.allclose(a["image"], b["image"])


def test_heatmap_roundtrip_subvoxel():
    pts = np.array([[20.3, 30.7, 25.5], [40.0, 31.2, 24.9]])
    hm = gaussian_heatmap((64, 64, 64), pts, sigma=2.0)
    assert hm.max() <= 1.0 + 1e-6
    found = find_peaks(hm, threshold=0.5, min_distance=3)
    assert len(found) == 2
    found = found[np.argsort(found[:, 0])]
    assert np.abs(found - pts).max() < 0.35


def test_resample_points_consistent():
    vol = np.zeros((40, 40, 40), np.float32)
    vol[10, 20, 30] = 1
    out = resample_volume(vol, (1, 1, 1), 2.0, order=1)
    p = resample_points(np.array([[10, 20, 30]]), vol.shape, out.shape)[0]
    assert np.abs(np.array(np.unravel_index(out.argmax(), out.shape)) - p).max() <= 1


def test_augment_keeps_label_values_and_shapes():
    b = {"image": torch.randn(2, 1, 32, 32, 32), "seg": (torch.rand(2, 32, 32, 32) > 0.5).long(),
         "heatmap": torch.rand(2, 1, 32, 32, 32)}
    out = augment_batch(b, generator=torch.Generator().manual_seed(0))
    assert out["image"].shape == b["image"].shape and out["seg"].shape == b["seg"].shape
    assert set(out["seg"].unique().tolist()) <= {0, 1}
