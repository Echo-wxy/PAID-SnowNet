"""Small utilities: reproducibility, config, checkpoints, model statistics."""
from __future__ import annotations

import os
import random

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.sum += float(val) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path)


def load_checkpoint(model, path: str, map_location="cpu", strict: bool = True) -> dict:
    ckpt = torch.load(path, map_location=map_location)
    sd = ckpt.get("model", ckpt)
    model.load_state_dict(sd, strict=strict)
    return ckpt


def count_parameters(model) -> float:
    """Trainable parameters in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def estimate_flops(model, input_size=(1, 3, 480, 640)) -> float | None:
    """GFLOPs via thop, if installed; otherwise None."""
    try:
        from thop import profile
    except ImportError:
        return None
    model_was_training = model.training
    model.eval()
    x = torch.zeros(*input_size)
    with torch.no_grad():
        macs, _ = profile(model, inputs=(x,), verbose=False)
    if model_was_training:
        model.train()
    return macs * 2 / 1e9  # MACs -> FLOPs
