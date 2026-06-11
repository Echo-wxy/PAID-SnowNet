"""Reproduce the SIRM convergence study (Fig. 5): metrics vs. iteration count T.

Evaluates a trained checkpoint at T = 1..5 on the test set and writes a plot
plus a CSV. This is the empirical evidence that the O(1/sqrt(T)) non-divergence
guarantee (Proposition 1) is tight in practice and that T=3 is the plateau.

Usage:
    python -m scripts.plot_convergence --config configs/snow100k.yaml \
        --ckpt experiments/paidsnownet_snow100k/best.pth --data datasets/Snow100K-S
"""
from __future__ import annotations

import argparse
import csv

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
    ap.add_argument("--data", default=None)
    ap.add_argument("--max_T", type=int, default=5)
    ap.add_argument("--out", default="convergence.png")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    model = build_model(cfg).to(device).eval()
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["model"] if "model" in ck else ck)

    root = args.data or cfg["data"]["test_root"]
    loader = DataLoader(SnowDataset(root, mode="test", use_mask=False), batch_size=1, num_workers=4)

    rows = []
    for T in range(1, args.max_T + 1):
        pm, sm = AverageMeter(), AverageMeter()
        with torch.no_grad():
            for batch in loader:
                Y, gt = batch["lq"].to(device), batch["gt"].to(device)
                pred = model(Y, T=T, return_all=False)
                pm.update(psnr(pred, gt).item(), Y.size(0))
                sm.update(ssim(pred, gt).item(), Y.size(0))
        rows.append((T, pm.avg, sm.avg))
        print(f"T={T}: PSNR {pm.avg:.3f} dB  SSIM {sm.avg:.4f}")

    with open(args.out.replace(".png", ".csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["T", "PSNR", "SSIM"]); w.writerows(rows)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Ts = [r[0] for r in rows]
        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(Ts, [r[1] for r in rows], "o-", color="tab:blue", label="PSNR")
        ax1.set_xlabel("Iteration count T"); ax1.set_ylabel("PSNR (dB)", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(Ts, [r[2] for r in rows], "s--", color="tab:green", label="SSIM")
        ax2.set_ylabel("SSIM", color="tab:green")
        fig.tight_layout(); fig.savefig(args.out, dpi=150)
        print(f"Saved plot to {args.out}")
    except ImportError:
        print("matplotlib not installed; wrote CSV only.")


if __name__ == "__main__":
    main()
