"""Lightweight U-Net used as the learned deep prior U(.; Theta) inside SIRM.

A single instance is shared across all unrolling iterations (weight sharing,
Eq. 11), so its parameters are counted once. The network predicts a residual
that is added to its input, which makes the identity map easy to represent and
stabilises the early iterations of the unrolled solver.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
        nn.SiLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
        nn.SiLU(inplace=True),
    )


class UNet(nn.Module):
    """4-level encoder/decoder U-Net.

    Args:
        in_ch / out_ch: image channels (3 for RGB).
        base: base channel count (paper default 64). Channels follow
            ``[base, 2base, 4base, 8base]`` for the four encoder levels.
        residual: if True, output = input + network(input).
    """

    def __init__(self, in_ch: int = 3, out_ch: int = 3, base: int = 64, residual: bool = True):
        super().__init__()
        self.residual = residual
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8

        self.enc1 = _conv_block(in_ch, c1)
        self.enc2 = _conv_block(c1, c2)
        self.enc3 = _conv_block(c2, c3)
        self.bottleneck = _conv_block(c3, c4)
        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = _conv_block(c4, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = _conv_block(c3, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = _conv_block(c2, c1)

        self.head = nn.Conv2d(c1, out_ch, 1)
        nn.init.zeros_(self.head.weight)   # start near identity
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def _pad_to_multiple(x: torch.Tensor, m: int = 8) -> tuple[torch.Tensor, tuple[int, int]]:
        _, _, h, w = x.shape
        ph = (m - h % m) % m
        pw = (m - w % m) % m
        if ph or pw:
            x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
        return x, (h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = x
        x, (h, w) = self._pad_to_multiple(x, 8)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        out = self.head(d1)[..., :h, :w]
        if self.residual:
            out = inp + out
        return out
