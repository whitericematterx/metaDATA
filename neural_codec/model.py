"""Fully convolutional restoration network for raw file2video frames."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        if out_channels % 4 != 0:
            raise ValueError("out_channels must be divisible by 4 for GroupNorm")
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RestorationUNet(nn.Module):
    """Variable-size U-Net predicting a restored RGB frame.

    file2video has no palette or cells, so the output is a three-channel
    image. Bytes are recovered by rounding output x 255.
    """

    def __init__(self, base_channels: int = 32):
        super().__init__()
        base = int(base_channels)

        self.enc1 = ConvBlock(3, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.bottleneck = ConvBlock(base * 4, base * 8)

        self.dec3 = ConvBlock(base * 8 + base * 4, base * 4)
        self.dec2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.dec1 = ConvBlock(base * 2 + base, base)
        self.out = nn.Conv2d(base, 3, 1)
        self.pool = nn.MaxPool2d(2)

    @staticmethod
    def _upsample(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected input shaped Nx3xHxW")

        height, width = x.shape[-2:]
        pad_h = (8 - height % 8) % 8
        pad_w = (8 - width % 8) % 8
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bottleneck = self.bottleneck(self.pool(e3))

        d3 = self.dec3(
            torch.cat([self._upsample(bottleneck, e3.shape[-2:]), e3], dim=1)
        )
        d2 = self.dec2(
            torch.cat([self._upsample(d3, e2.shape[-2:]), e2], dim=1)
        )
        d1 = self.dec1(
            torch.cat([self._upsample(d2, e1.shape[-2:]), e1], dim=1)
        )
        restored = torch.sigmoid(self.out(d1))
        return restored[:, :, :height, :width]


RestorationNet = RestorationUNet
