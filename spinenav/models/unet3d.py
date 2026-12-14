"""Multi-task residual 3D U-Net: shared encoder/decoder with a segmentation head and a
landmark-heatmap regression head."""
from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock3D(nn.Module):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=1, bias=False)
        self.n1 = nn.InstanceNorm3d(cout, affine=True)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.n2 = nn.InstanceNorm3d(cout, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv3d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        y = self.act(self.n1(self.conv1(x)))
        y = self.n2(self.conv2(self.drop(y)))
        return self.act(y + self.skip(x))


class SpineNet3D(nn.Module):
    """Input (B,1,D,H,W) with D,H,W divisible by 2**(depth-1).

    Returns {"seg": (B,n_classes,D,H,W) logits, "heatmap": (B,1,D,H,W)}.
    """

    def __init__(self, in_channels: int = 1, n_classes: int = 2, base: int = 16, depth: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        ch = [base * 2**i for i in range(depth)]
        self.enc = nn.ModuleList([ResBlock3D(in_channels, ch[0])])
        self.down = nn.ModuleList()
        for i in range(1, depth):
            self.down.append(nn.Sequential(
                nn.Conv3d(ch[i - 1], ch[i], 3, stride=2, padding=1, bias=False),
                nn.InstanceNorm3d(ch[i], affine=True), nn.LeakyReLU(0.01, inplace=True)))
            self.enc.append(ResBlock3D(ch[i], ch[i], dropout if i == depth - 1 else 0.0))
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(depth - 1, 0, -1):
            self.up.append(nn.ConvTranspose3d(ch[i], ch[i - 1], 2, stride=2))
            self.dec.append(ResBlock3D(2 * ch[i - 1], ch[i - 1]))
        self.seg_head = nn.Conv3d(ch[0], n_classes, 1)
        self.hm_head = nn.Sequential(
            nn.Conv3d(ch[0], ch[0], 3, padding=1), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(ch[0], 1, 1))
        self.divisor = 2 ** (depth - 1)

    def forward(self, x):
        skips = []
        x = self.enc[0](x)
        for down, enc in zip(self.down, self.enc[1:]):
            skips.append(x)
            x = enc(down(x))
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], dim=1))
        return {"seg": self.seg_head(x), "heatmap": self.hm_head(x)}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
