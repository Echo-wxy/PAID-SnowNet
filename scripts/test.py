"""Evaluate a trained PAID-SnowNet checkpoint on a test set.

Usage:
    python -m scripts.test --config configs/snow100k.yaml \
        --ckpt experiments/paidsnownet_snow100k/best.pth \
        --data datasets/Snow100K-L --save results/Snow100K-L
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from paidsnownet.build import build_model
from paidsnownet.data import SnowDataset
from paidsnownet.metrics import psnr, ssim, edge_preservation
from paidsnownet.utils import AverageMeter, load_config


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=None, help="override test root")
    ap.add_argument("--save", default=None, help="dir to save restored images")
    ap.add_argument("--lpips", action="store_true", help="also compute LPIPS (needs lpips pkg)")
    ap.add_argument("--cpu", action="store_true")
    return ap.parse_args()


def save_img(t: torch.Tensor, path: str):
    x = (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(x, cv2.COLOR_RGB2BGR))


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"

    model = build_model(cfg).to(device).eval()
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["model"] if "model" in ck else ck)

    root = args.data or cfg["data"]["test_root"]
    ds = SnowDataset(root, mode="test", use_mask=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)

    lpips_metric = None
    if args.lpips:
        from paidsnownet.metrics import LPIPSMetric
        lpips_metric = LPIPSMetric(device=device)

    if args.save:
        os.makedirs(args.save, exist_ok=True)

    pm, sm, em, lm = AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter()
    with torch.no_grad():
        for batch in loader:
            Y = batch["lq"].to(device)
            pred = model.restore(Y)
            if "gt" in batch:
                gt = batch["gt"].to(device)
                pm.update(psnr(pred, gt).item(), Y.size(0))
                sm.update(ssim(pred, gt).item(), Y.size(0))
                em.update(edge_preservation(pred, gt))
                if lpips_metric is not None:
                    lm.update(lpips_metric(pred, gt))
            if args.save:
                save_img(pred[0], os.path.join(args.save, batch["name"][0]))

    print(f"Results on {root} (n={len(ds)}):")
    print(f"  PSNR: {pm.avg:.3f} dB")
    print(f"  SSIM: {sm.avg:.4f}")
    print(f"  Edge Preservation: {em.avg:.4f}")
    if lpips_metric is not None:
        print(f"  LPIPS: {lm.avg:.4f}")


if __name__ == "__main__":
    main()
