"""Train PAID-SnowNet.

Usage:
    python -m scripts.train --config configs/snow100k.yaml
    python -m scripts.train --config configs/snow100k.yaml --epochs 1 --cpu  # quick check
"""
from __future__ import annotations

import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from paidsnownet.build import build_model
from paidsnownet.data import SnowDataset
from paidsnownet.losses import PAIDLoss
from paidsnownet.metrics import psnr, ssim
from paidsnownet.utils import (AverageMeter, count_parameters, load_config,
                               save_checkpoint, set_seed)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--resume", default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs

    device = "cpu" if args.cpu or cfg.get("device") == "cpu" or not torch.cuda.is_available() else "cuda"

    # data
    dcfg, tcfg = cfg["data"], cfg["train"]
    train_set = SnowDataset(dcfg["train_root"], mode="train",
                            crop_size=dcfg["crop_size"], use_mask=dcfg["use_mask"])
    val_set = SnowDataset(dcfg["val_root"], mode="test", use_mask=False)
    train_loader = DataLoader(train_set, batch_size=tcfg["batch_size"], shuffle=True,
                              num_workers=dcfg["num_workers"], pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                            num_workers=max(1, dcfg["num_workers"] // 2))

    # model + loss + optim
    model = build_model(cfg).to(device)
    print(f"Model: {cfg['model']['preset']} preset, {count_parameters(model):.2f} M trainable params")
    crit = PAIDLoss(T=cfg["sirm"]["T"], lam_p=cfg["loss"]["lam_p"], lam_e=cfg["loss"]["lam_e"],
                    lam_phys=cfg["loss"]["lam_phys"], lam_mask=cfg["loss"]["lam_mask"],
                    perceptual_pretrained=cfg["loss"]["perceptual_pretrained"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg["epochs"], eta_min=tcfg["eta_min"])
    use_amp = bool(tcfg.get("amp", True)) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_psnr = 0, 0.0
    save_dir = tcfg["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); start_epoch = ck["epoch"] + 1
        best_psnr = ck.get("best_psnr", 0.0)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, tcfg["epochs"]):
        model.train()
        meter = AverageMeter()
        t0 = time.time()
        for it, batch in enumerate(train_loader):
            Y = batch["lq"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            mask = batch.get("mask")
            mask = mask.to(device) if mask is not None else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(Y)
                total, terms = crit(out, Y, gt, mask)
            scaler.scale(total).backward()
            if tcfg.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            meter.update(total.item(), Y.size(0))
            if it % tcfg["log_interval"] == 0:
                msg = " ".join(f"{k}:{v.item():.4f}" for k, v in terms.items())
                print(f"ep{epoch} it{it}/{len(train_loader)} {msg}")
        sched.step()

        # validation
        if epoch % tcfg["val_interval"] == 0:
            model.eval()
            pm, sm = AverageMeter(), AverageMeter()
            with torch.no_grad():
                for batch in val_loader:
                    Y = batch["lq"].to(device)
                    gt = batch["gt"].to(device)
                    pred = model.restore(Y)
                    pm.update(psnr(pred, gt).item(), Y.size(0))
                    sm.update(ssim(pred, gt).item(), Y.size(0))
            print(f"[val] epoch {epoch}: PSNR {pm.avg:.3f} dB  SSIM {sm.avg:.4f}  "
                  f"(train loss {meter.avg:.4f}, {time.time()-t0:.1f}s)")

            ckpt = {"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch, "best_psnr": best_psnr,
                    "config": cfg}
            save_checkpoint(ckpt, os.path.join(save_dir, "last.pth"))
            if pm.avg > best_psnr:
                best_psnr = pm.avg
                ckpt["best_psnr"] = best_psnr
                save_checkpoint(ckpt, os.path.join(save_dir, "best.pth"))
                print(f"  -> new best PSNR {best_psnr:.3f} dB, saved best.pth")

    print(f"Training finished. Best val PSNR: {best_psnr:.3f} dB")


if __name__ == "__main__":
    main()
