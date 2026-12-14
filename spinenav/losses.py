"""Multi-task loss: (soft Dice + cross-entropy) for segmentation and foreground-weighted
MSE for landmark heatmaps."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Batch soft Dice over foreground classes (class 0 = background is ignored)."""
    n = logits.shape[1]
    probs = logits.softmax(1)
    onehot = F.one_hot(target, n).permute(0, 4, 1, 2, 3).to(probs)
    dims = (0, 2, 3, 4)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice[1:].mean()


def weighted_heatmap_loss(pred: torch.Tensor, target: torch.Tensor, fg_weight: float = 10.0) -> torch.Tensor:
    """MSE with weight 1 + fg_weight * target, so the sparse Gaussian peaks are not drowned
    out by the ~99% zero background."""
    w = 1 + fg_weight * target
    return (w * (pred - target) ** 2).sum() / w.sum()


class MultiTaskLoss(nn.Module):
    def __init__(self, w_dice: float = 1.0, w_ce: float = 1.0, w_heatmap: float = 10.0,
                 fg_weight: float = 10.0):
        super().__init__()
        self.w_dice, self.w_ce, self.w_hm, self.fg_weight = w_dice, w_ce, w_heatmap, fg_weight

    def forward(self, out: dict, seg: torch.Tensor, heatmap: torch.Tensor) -> dict:
        dice = soft_dice_loss(out["seg"], seg)
        ce = F.cross_entropy(out["seg"], seg)
        hm = weighted_heatmap_loss(out["heatmap"], heatmap, self.fg_weight)
        total = self.w_dice * dice + self.w_ce * ce + self.w_hm * hm
        return {"loss": total, "dice": dice.detach(), "ce": ce.detach(), "heatmap": hm.detach()}
