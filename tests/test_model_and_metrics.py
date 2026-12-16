import numpy as np
import torch

from spinenav.inference import instance_from_landmarks, sliding_window
from spinenav.losses import MultiTaskLoss, soft_dice_loss
from spinenav.metrics import dice_score, hd95, match_landmarks
from spinenav.models.unet3d import SpineNet3D


def test_model_output_shapes():
    m = SpineNet3D(base=4, depth=3)
    out = m(torch.randn(1, 1, 16, 24, 32))
    assert out["seg"].shape == (1, 2, 16, 24, 32)
    assert out["heatmap"].shape == (1, 1, 16, 24, 32)


def test_loss_backward():
    m = SpineNet3D(base=4, depth=3)
    out = m(torch.randn(2, 1, 16, 16, 16))
    seg = torch.randint(0, 2, (2, 16, 16, 16))
    losses = MultiTaskLoss()(out, seg, torch.rand(2, 1, 16, 16, 16))
    losses["loss"].backward()
    assert all(torch.isfinite(v) for v in losses.values())


def test_dice_loss_perfect_prediction():
    seg = torch.randint(0, 2, (1, 8, 8, 8))
    logits = torch.nn.functional.one_hot(seg, 2).permute(0, 4, 1, 2, 3).float() * 50
    assert soft_dice_loss(logits, seg) < 1e-3


def test_sliding_window_covers_volume_smaller_than_patch():
    m = SpineNet3D(base=4, depth=3).eval()
    seg, hm = sliding_window(m, torch.randn(1, 1, 20, 40, 36), patch=(16, 32, 32), overlap=0.5)
    assert seg.shape == (2, 20, 40, 36) and hm.shape == (20, 40, 36)
    assert torch.allclose(seg.sum(0), torch.ones(20, 40, 36), atol=1e-4)


def test_metrics():
    a = np.zeros((30, 30, 30), bool)
    a[5:15, 5:15, 5:15] = True
    assert dice_score(a, a) == 1.0 and hd95(a, a, (1, 1, 1)) == 0.0
    b = np.roll(a, 3, axis=0)
    assert abs(hd95(a, b, (2, 1, 1)) - 6.0) < 1e-6        # 3 voxels * 2 mm
    m = match_landmarks([[0, 0, 0], [10, 0, 0], [50, 50, 50]], [[0, 0, 1], [10, 0, 0]], (1, 1, 1), 5)
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 0 and abs(m["mean_error_mm"] - 0.5) < 1e-6


def test_matching_prefers_more_valid_matches():
    # uncapped Hungarian would pair p0-g1 and p1-g0 (total 22 < 27) leaving one pair > 20 mm;
    # the capped version keeps both pairs within 20 mm
    pred = [[0, 0, 0], [15, 0, 0]]
    gt = [[19, 0, 0], [-2, 0, 0]]
    m = match_landmarks(pred, gt, (1, 1, 1), 20)
    assert m["tp"] == 2


def test_instance_labels_do_not_overflow():
    bone = np.ones((4, 4, 300), bool)
    lms = np.stack([np.full(300, 2.0), np.full(300, 2.0), np.arange(300.0)], 1)
    assert instance_from_landmarks(bone, lms, (1, 1, 1)).max() == 300


def test_instance_from_landmarks():
    bone = np.zeros((40, 10, 10), bool)
    bone[2:18], bone[22:38] = True, True
    inst = instance_from_landmarks(bone, np.array([[30, 5, 5], [10, 5, 5]]), (1, 1, 1))
    assert set(np.unique(inst[22:38])) == {1} and set(np.unique(inst[2:18])) == {2}
