"""Image-quality metrics.

PSNR / SSIM are implemented in torch (data range 1.0, RGB). SSIM uses an 11x11
Gaussian window following Wang et al. 2004, matching the convention used by the
BasicSR / desnowing literature so numbers are comparable. LPIPS and FID are
optional (require the ``lpips`` and ``pytorch-fid`` packages) and degrade
gracefully if those are not installed. Edge Preservation (EP) is the F1 score
of Canny edge maps (Table 4 of the paper).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Per-image PSNR (mean over the batch)."""
    pred = pred.clamp(0, data_range)
    mse = F.mse_loss(pred, target, reduction="none").flatten(1).mean(1)
    return (10.0 * torch.log10(data_range ** 2 / (mse + 1e-12))).mean()


def _gaussian_window(window_size: int, sigma: float, channels: int) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(1)
    win2d = (g @ g.t()).unsqueeze(0).unsqueeze(0)
    return win2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0,
         window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    pred = pred.clamp(0, data_range)
    c = pred.shape[1]
    win = _gaussian_window(window_size, sigma, c).to(pred.device, pred.dtype)
    pad = window_size // 2

    def filt(x):
        return F.conv2d(x, win, padding=pad, groups=c)

    mu1, mu2 = filt(pred), filt(target)
    mu1_sq, mu2_sq, mu12 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1 = filt(pred ** 2) - mu1_sq
    sigma2 = filt(target ** 2) - mu2_sq
    sigma12 = filt(pred * target) - mu12

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    s = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1 + sigma2 + c2))
    return s.mean()


def edge_preservation(pred: torch.Tensor, target: torch.Tensor,
                      low: int = 50, high: int = 150) -> float:
    """F1 of Canny edge maps between restored and GT images (Table 4)."""
    import cv2

    def edges(x):
        x = (x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        gray = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        return (cv2.Canny(gray, low, high) > 0)

    f1s = []
    for i in range(pred.shape[0]):
        ep, et = edges(pred[i]), edges(target[i])
        tp = np.logical_and(ep, et).sum()
        fp = np.logical_and(ep, ~et).sum()
        fn = np.logical_and(~ep, et).sum()
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1s.append(2 * prec * rec / (prec + rec + 1e-8))
    return float(np.mean(f1s))


class LPIPSMetric:
    """Thin wrapper around the ``lpips`` package (optional dependency)."""

    def __init__(self, net: str = "alex", device: str = "cpu"):
        import lpips  # noqa: F401

        self.model = lpips.LPIPS(net=net).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        # lpips expects inputs in [-1, 1]
        p = pred.clamp(0, 1) * 2 - 1
        t = target.clamp(0, 1) * 2 - 1
        return float(self.model(p.to(self.device), t.to(self.device)).mean())
