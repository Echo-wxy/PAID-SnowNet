"""Build a PAID-SnowNet model from a config dict (handles presets)."""
from __future__ import annotations

from .models import PAIDSnowNet, SIRMConfig

_PRESETS = {
    "default": dict(spm_ch=64, unet_base=64),       # ~8 M params, faithful to "base 64"
    "paper_scale": dict(spm_ch=128, unet_base=152),  # ~45 M params, reported budget
}


def build_model(cfg: dict) -> PAIDSnowNet:
    mcfg = cfg["model"]
    preset = mcfg.get("preset", "default")
    if preset in _PRESETS:
        chans = _PRESETS[preset]
    elif preset == "custom":
        chans = dict(spm_ch=mcfg["spm_ch"], unet_base=mcfg["unet_base"])
    else:
        raise ValueError(f"unknown model.preset: {preset}")

    scfg = cfg["sirm"]
    sirm_cfg = SIRMConfig(
        T=scfg["T"], eta0=scfg["eta0"], eps_a=scfg["eps_a"],
        alpha_w=scfg["alpha_w"], beta_w=scfg["beta_w"], gamma_w=scfg["gamma_w"],
        lam1=scfg["lam1"], lam2=scfg["lam2"], eps_c=scfg["eps_c"],
        detach_G=scfg["detach_G"], use_snow_residual=scfg["use_snow_residual"],
        detach_snow=scfg["detach_snow"],
    )
    return PAIDSnowNet(rho_s=mcfg.get("rho_s", 0.9), sirm_cfg=sirm_cfg, **chans)
