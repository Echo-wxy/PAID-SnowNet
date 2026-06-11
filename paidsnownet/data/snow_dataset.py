"""Paired snow dataset compatible with the standard Snow100K / CSD / SRRS layout.

Expected directory structure (matches the GridFormer Snow100K release)::

    <root>/gt/         clean ground-truth images
    <root>/synthetic/  snowy (degraded) images, same file names as gt
    <root>/mask/       (optional) snow masks, same file names

Pairs are matched by file name. RealSnow-style real captures may have no GT;
pass ``require_gt=False`` to load LQ-only.
"""
from __future__ import annotations

import os
from glob import glob

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".bmp")


def _list_images(d: str) -> list[str]:
    files: list[str] = []
    for e in _EXTS:
        files += glob(os.path.join(d, f"*{e}"))
        files += glob(os.path.join(d, f"*{e.upper()}"))
    return sorted(files)


def _read(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


class SnowDataset(Dataset):
    def __init__(
        self,
        root: str,
        mode: str = "train",
        crop_size: int = 256,
        use_mask: bool = False,
        require_gt: bool = True,
        gt_dir: str = "gt",
        lq_dir: str = "synthetic",
        mask_dir: str = "mask",
    ):
        super().__init__()
        self.mode = mode
        self.crop_size = crop_size
        self.use_mask = use_mask
        self.require_gt = require_gt

        self.lq_root = os.path.join(root, lq_dir)
        self.gt_root = os.path.join(root, gt_dir)
        self.mask_root = os.path.join(root, mask_dir)

        self.lq_files = _list_images(self.lq_root)
        if not self.lq_files:
            raise RuntimeError(f"No images found under {self.lq_root}")

    def __len__(self) -> int:
        return len(self.lq_files)

    def _paired_path(self, lq_path: str, root: str) -> str:
        name = os.path.basename(lq_path)
        cand = os.path.join(root, name)
        if os.path.exists(cand):
            return cand
        stem = os.path.splitext(name)[0]
        for e in _EXTS:
            c = os.path.join(root, stem + e)
            if os.path.exists(c):
                return c
        return cand  # may not exist; caller decides

    def __getitem__(self, idx: int) -> dict:
        lq_path = self.lq_files[idx]
        lq = _read(lq_path)

        gt = None
        if self.require_gt:
            gt = _read(self._paired_path(lq_path, self.gt_root))

        mask = None
        if self.use_mask:
            mpath = self._paired_path(lq_path, self.mask_root)
            if os.path.exists(mpath):
                m = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
                mask = m[..., None]

        # geometric augmentation / cropping for training
        if self.mode == "train" and gt is not None:
            h, w, _ = lq.shape
            cs = self.crop_size
            if h < cs or w < cs:
                pad_h, pad_w = max(0, cs - h), max(0, cs - w)
                lq = np.pad(lq, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                gt = np.pad(gt, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                if mask is not None:
                    mask = np.pad(mask, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                h, w, _ = lq.shape
            top = np.random.randint(0, h - cs + 1)
            left = np.random.randint(0, w - cs + 1)
            sl = (slice(top, top + cs), slice(left, left + cs))
            lq, gt = lq[sl], gt[sl]
            if mask is not None:
                mask = mask[sl]
            if np.random.rand() < 0.5:
                lq, gt = lq[:, ::-1], gt[:, ::-1]
                if mask is not None:
                    mask = mask[:, ::-1]
            if np.random.rand() < 0.5:
                lq, gt = lq[::-1], gt[::-1]
                if mask is not None:
                    mask = mask[::-1]

        sample = {"lq": torch.from_numpy(np.ascontiguousarray(lq)).permute(2, 0, 1),
                  "name": os.path.basename(lq_path)}
        if gt is not None:
            sample["gt"] = torch.from_numpy(np.ascontiguousarray(gt)).permute(2, 0, 1)
        if mask is not None:
            sample["mask"] = torch.from_numpy(np.ascontiguousarray(mask)).permute(2, 0, 1)
        return sample
