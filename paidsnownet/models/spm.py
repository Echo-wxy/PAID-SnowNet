"""Snow Physics Modeling (SPM) module (Methods, Eq. 5).

Three parallel convolutional branches with 3x3 / 5x5 / 7x7 kernels extract
degradation features at small / medium / large receptive fields. Their global
context is fused by softmax attention weights [alpha, beta, gamma] (Eq. 5), and
lightweight heads regress the physical maps that drive the SIRM solver:

    tau   in (0, 1]   scattering-induced transmittance   (sigmoid)
    M     in [0, 1]   soft snowflake occlusion mask       (sigmoid)
    S     in [0, 1]   snow-presence map                   (sigmoid)
    sigma > 0         global PSF spread (depth-from-defocus heuristic only)

The multi-scale design is *motivated by* (not a strict implementation of) the
coexistence of fine chromatic Rayleigh effects, medium-range Mie scattering and
large-scale blur; the branches learn data-driven features rather than closed-form
scattering coefficients.

``I_snow = rho_s * L_ambient * S`` with rho_s ~= 0.9 (snow albedo) and a learnable
ambient-illumination scalar ``L_ambient``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Branch(nn.Module):
    """Conv -> ReLU -> BatchNorm stack at a fixed kernel size (Fig. 3)."""

    def __init__(self, in_ch: int, ch: int, kernel: int):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, ch, kernel, padding=pad),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(ch),
            nn.Conv2d(ch, ch, kernel, padding=pad),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SPM(nn.Module):
    def __init__(self, in_ch: int = 3, ch: int = 64, rho_s: float = 0.9):
        super().__init__()
        self.ch = ch
        self.rho_s = rho_s

        self.branch3 = _Branch(in_ch, ch, 3)
        self.branch5 = _Branch(in_ch, ch, 5)
        self.branch7 = _Branch(in_ch, ch, 7)

        # adaptive fusion: softmax over GAP of concatenated branch features (Eq. 5)
        self.fuse_fc = nn.Linear(3 * ch, 3)

        # physical-map heads from the fused representation
        self.shared = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head_tau = nn.Conv2d(ch, 1, 3, padding=1)
        self.head_M = nn.Conv2d(ch, 1, 3, padding=1)
        self.head_S = nn.Conv2d(ch, 1, 3, padding=1)

        # global PSF spread sigma (used only by the depth-from-defocus heuristic)
        self.sigma_fc = nn.Sequential(nn.Linear(ch, ch // 4), nn.ReLU(inplace=True),
                                      nn.Linear(ch // 4, 1))
        # learnable ambient illumination scalar in (0, 1]
        self.l_ambient = nn.Parameter(torch.tensor(0.8))

    def forward(self, y: torch.Tensor) -> dict[str, torch.Tensor]:
        f1 = self.branch3(y)
        f2 = self.branch5(y)
        f3 = self.branch7(y)

        gap = torch.cat([f1, f2, f3], dim=1).mean(dim=(2, 3))   # (B, 3C)
        w = F.softmax(self.fuse_fc(gap), dim=1)                 # (B, 3) -> alpha,beta,gamma
        a, b, g = w[:, 0:1, None, None], w[:, 1:2, None, None], w[:, 2:3, None, None]
        fused = a * f1 + b * f2 + g * f3                        # (B, C, H, W)

        h = self.shared(fused)
        tau = torch.sigmoid(self.head_tau(h)).clamp(min=1e-3)   # (0,1]
        M = torch.sigmoid(self.head_M(h))                       # [0,1]
        S = torch.sigmoid(self.head_S(h))                       # [0,1]

        sigma = F.softplus(self.sigma_fc(h.mean(dim=(2, 3)))).squeeze(-1)  # (B,)
        l_ambient = self.l_ambient.clamp(0.0, 1.0)
        i_snow = self.rho_s * l_ambient * S

        return {
            "tau": tau,
            "M": M,
            "S": S,
            "I_snow": i_snow,
            "sigma": sigma,
            "fusion_weights": w,
        }
