"""Downstream task evaluation (Table 2b): detection (YOLOv8) and segmentation
(DeepLabV3+) under the pseudo-label protocol of Liu et al.

Protocol: off-the-shelf models (frozen, no fine-tuning) are run on the clean
ground-truth images to produce pseudo-labels, then on each candidate input
(snowy / restored). Detection reports mAP@0.5 against the GT pseudo-boxes;
segmentation reports mIoU against the GT pseudo-masks. Because all methods use
identical pseudo-labels, relative comparisons remain valid.

Notes / honest caveats:
  * Detection uses Ultralytics YOLOv8-L pretrained on COCO (matches the paper).
  * The paper specifies DeepLabV3+ with a Cityscapes-pretrained ResNet-101.
    Publicly redistributable weights for that exact setup are not bundled with
    torchvision; this script defaults to torchvision's
    ``deeplabv3_resnet101`` (COCO-VOC weights) and prints a warning. Point
    ``--seg_weights`` at a Cityscapes checkpoint to match the paper exactly.
  * This computes mAP@0.5 (box IoU>=0.5, greedy matching). It is a faithful but
    lightweight implementation, not the full COCO evaluator.

Dependencies (optional, install only if you run this script):
    pip install ultralytics

Usage:
    python -m scripts.eval_downstream --config configs/snow100k.yaml \
        --ckpt experiments/.../best.pth --data datasets/Snow100K-S --task detection
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from paidsnownet.build import build_model
from paidsnownet.data import SnowDataset
from paidsnownet.utils import load_config


# ----------------------------- detection (YOLOv8) ----------------------------- #
def _boxes_from_yolo(result):
    b = result.boxes
    if b is None or b.xyxy is None:
        return np.zeros((0, 4)), np.zeros((0,), dtype=int), np.zeros((0,))
    return (b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy())


def _ap50(pred_boxes, pred_cls, pred_conf, gt_boxes, gt_cls):
    """Simple class-agnostic-per-class AP@0.5 via greedy IoU matching."""
    def iou(a, b):
        x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
        x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        return inter / (area_a + area_b - inter + 1e-9)

    aps = []
    for c in np.unique(gt_cls):
        gt = gt_boxes[gt_cls == c]
        order = np.argsort(-pred_conf[pred_cls == c])
        pb = pred_boxes[pred_cls == c][order]
        matched = np.zeros(len(gt), dtype=bool)
        tp = np.zeros(len(pb)); fp = np.zeros(len(pb))
        for i, box in enumerate(pb):
            if len(gt) == 0:
                fp[i] = 1; continue
            ious = iou(box, gt)
            j = int(np.argmax(ious))
            if ious[j] >= 0.5 and not matched[j]:
                tp[i] = 1; matched[j] = True
            else:
                fp[i] = 1
        if len(gt) == 0:
            continue
        tpc, fpc = np.cumsum(tp), np.cumsum(fp)
        rec = tpc / (len(gt) + 1e-9)
        prec = tpc / (tpc + fpc + 1e-9)
        # 11-point interpolation
        ap = np.mean([prec[rec >= t].max() if np.any(rec >= t) else 0 for t in np.linspace(0, 1, 11)])
        aps.append(ap)
    return float(np.mean(aps)) if aps else 0.0


def run_detection(model, loader, device, input_kind):
    from ultralytics import YOLO
    yolo = YOLO("yolov8l.pt")

    def to_np(t):
        return (t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    scores = []
    with torch.no_grad():
        for batch in loader:
            Y = batch["lq"].to(device)
            gt = batch["gt"].to(device)
            gt_res = yolo(to_np(gt), verbose=False)[0]
            gb, gc, _ = _boxes_from_yolo(gt_res)
            if len(gb) == 0:
                continue
            if input_kind == "snowy":
                img = to_np(Y)
            elif input_kind == "restored":
                img = to_np(model.restore(Y))
            else:  # clean upper bound
                img = to_np(gt)
            pr = yolo(img, verbose=False)[0]
            pb, pc, pf = _boxes_from_yolo(pr)
            scores.append(_ap50(pb, pc, pf, gb, gc))
    return float(np.mean(scores)) if scores else 0.0


# ----------------------------- segmentation ----------------------------------- #
def run_segmentation(model, loader, device, input_kind, seg_weights=None):
    import torchvision
    if seg_weights:
        seg = torchvision.models.segmentation.deeplabv3_resnet101(weights=None)
        seg.load_state_dict(torch.load(seg_weights, map_location=device))
    else:
        print("[warn] using torchvision COCO-VOC DeepLabV3+ weights, not Cityscapes "
              "(see script docstring); pass --seg_weights to match the paper.")
        seg = torchvision.models.segmentation.deeplabv3_resnet101(weights="DEFAULT")
    seg = seg.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def predict(x):
        return seg((x - mean) / std)["out"].argmax(1)

    ious = []
    with torch.no_grad():
        for batch in loader:
            Y, gt = batch["lq"].to(device), batch["gt"].to(device)
            gt_lab = predict(gt)
            x = Y if input_kind == "snowy" else (model.restore(Y) if input_kind == "restored" else gt)
            pred = predict(x)
            inter, union = 0.0, 0.0
            for c in torch.unique(gt_lab):
                p, g = (pred == c), (gt_lab == c)
                inter += (p & g).sum().item()
                union += (p | g).sum().item()
            ious.append(inter / (union + 1e-9))
    return float(np.mean(ious)) if ious else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--task", choices=["detection", "segmentation"], default="detection")
    ap.add_argument("--seg_weights", default=None)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    model = build_model(cfg).to(device).eval()
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["model"] if "model" in ck else ck)

    root = args.data or cfg["data"]["test_root"]
    loader = DataLoader(SnowDataset(root, mode="test", use_mask=False), batch_size=1, num_workers=4)

    runner = run_detection if args.task == "detection" else run_segmentation
    kwargs = {} if args.task == "detection" else {"seg_weights": args.seg_weights}
    for kind in ["snowy", "restored", "clean"]:
        score = runner(model, loader, device, kind, **kwargs)
        metric = "mAP@0.5" if args.task == "detection" else "mIoU"
        print(f"{args.task} {metric} on {kind:8s} input: {score:.4f}")


if __name__ == "__main__":
    main()
