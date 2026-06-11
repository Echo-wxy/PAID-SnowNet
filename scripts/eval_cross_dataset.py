"""Cross-dataset generalization (Table 2a).

Evaluate a Snow100K-trained checkpoint, without fine-tuning, on additional
datasets (CSD, SRRS, RealSnow). RealSnow-style real captures may lack GT; pass
``--no_gt`` to only save restored outputs.

Usage:
    python -m scripts.eval_cross_dataset --config configs/snow100k.yaml \
        --ckpt experiments/.../best.pth \
        --datasets datasets/CSD/Test datasets/SRRS/Test
"""
from __future__ import annotations

import argparse
import os

import torch
from torch.utils.data import DataLoader

from paidsnownet.build import build_model
from paidsnownet.data import SnowDataset
from paidsnownet.metrics import psnr, ssim
from paidsnownet.utils import AverageMeter, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--no_gt", action="store_true", help="datasets without ground truth")
    ap.add_argument("--save", default=None)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    model = build_model(cfg).to(device).eval()
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["model"] if "model" in ck else ck)

    for root in args.datasets:
        ds = SnowDataset(root, mode="test", use_mask=False, require_gt=not args.no_gt)
        loader = DataLoader(ds, batch_size=1, num_workers=4)
        pm, sm = AverageMeter(), AverageMeter()
        with torch.no_grad():
            for batch in loader:
                Y = batch["lq"].to(device)
                pred = model.restore(Y)
                if "gt" in batch:
                    gt = batch["gt"].to(device)
                    pm.update(psnr(pred, gt).item(), Y.size(0))
                    sm.update(ssim(pred, gt).item(), Y.size(0))
                if args.save:
                    import cv2, numpy as np
                    d = os.path.join(args.save, os.path.basename(root.rstrip("/")))
                    os.makedirs(d, exist_ok=True)
                    x = (pred[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
                    cv2.imwrite(os.path.join(d, batch["name"][0]), cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
        if not args.no_gt:
            print(f"{root}: PSNR {pm.avg:.3f} dB  SSIM {sm.avg:.4f}  (n={len(ds)})")
        else:
            print(f"{root}: restored {len(ds)} images (no GT)")


if __name__ == "__main__":
    main()
