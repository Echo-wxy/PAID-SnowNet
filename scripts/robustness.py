"""Robustness evaluation (Supplementary Table S5).

Evaluate a trained checkpoint under added Gaussian noise and under synthetic
extra snow occlusion at varying coverage. Reports PSNR/SSIM per perturbation.

Usage:
    python -m scripts.robustness --config configs/snow100k.yaml \
        --ckpt experiments/.../best.pth --data datasets/Snow100K-S
"""
from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from paidsnownet.build import build_model
from paidsnownet.data import SnowDataset
from paidsnownet.metrics import psnr, ssim
from paidsnownet.utils import AverageMeter, load_config, set_seed


def add_gaussian(Y, sigma):
    return (Y + torch.randn_like(Y) * (sigma / 255.0)).clamp(0, 1)


def add_snow(Y, coverage):
    """Overlay random bright blobs to emulate denser snow coverage."""
    b, c, h, w = Y.shape
    mask = (torch.rand(b, 1, h, w, device=Y.device) < coverage).float()
    # soften the mask
    k = torch.ones(1, 1, 5, 5, device=Y.device) / 25.0
    mask = torch.nn.functional.conv2d(mask, k, padding=2).clamp(0, 1)
    snow = torch.ones_like(Y) * 0.9
    return (Y * (1 - mask) + snow * mask).clamp(0, 1)


def evaluate(model, loader, device, perturb):
    pm, sm = AverageMeter(), AverageMeter()
    with torch.no_grad():
        for batch in loader:
            Y, gt = batch["lq"].to(device), batch["gt"].to(device)
            Yp = perturb(Y)
            pred = model.restore(Yp)
            pm.update(psnr(pred, gt).item(), Y.size(0))
            sm.update(ssim(pred, gt).item(), Y.size(0))
    return pm.avg, sm.avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    model = build_model(cfg).to(device).eval()
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["model"] if "model" in ck else ck)

    root = args.data or cfg["data"]["test_root"]
    loader = DataLoader(SnowDataset(root, mode="test", use_mask=False), batch_size=1, num_workers=4)

    print("== Gaussian noise ==")
    for sigma in [0, 10, 20, 30]:
        p, s = evaluate(model, loader, device, lambda Y: add_gaussian(Y, sigma))
        print(f"  sigma={sigma:2d}: PSNR {p:.3f} dB  SSIM {s:.4f}")

    print("== Extra snow coverage ==")
    for cov in [0.2, 0.4, 0.6, 0.8]:
        p, s = evaluate(model, loader, device, lambda Y: add_snow(Y, cov))
        print(f"  coverage={cov:.0%}: PSNR {p:.3f} dB  SSIM {s:.4f}")


if __name__ == "__main__":
    main()
