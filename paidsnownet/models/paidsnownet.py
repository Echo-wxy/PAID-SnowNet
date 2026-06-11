"""Top-level PAID-SnowNet: SPM (encoder) -> SIRM (decoder), Fig. 1."""
from __future__ import annotations

import torch
import torch.nn as nn

from .spm import SPM
from .sirm import SIRM, SIRMConfig
from .unet import UNet


class PAIDSnowNet(nn.Module):
    def __init__(
        self,
        spm_ch: int = 64,
        unet_base: int = 64,
        rho_s: float = 0.9,
        sirm_cfg: SIRMConfig | None = None,
    ):
        super().__init__()
        self.spm = SPM(in_ch=3, ch=spm_ch, rho_s=rho_s)
        self.prior = UNet(in_ch=3, out_ch=3, base=unet_base, residual=True)
        self.sirm = SIRM(self.prior, sirm_cfg or SIRMConfig())

    def forward(self, Y: torch.Tensor, T: int | None = None, return_all: bool = True):
        """Restore a degraded image batch ``Y`` (B,3,H,W) in [0,1].

        Returns a dict with the restored image, the intermediate iterates and
        the physical maps (used by the loss and for visualisation).
        """
        phys = self.spm(Y)
        J_final, iterates = self.sirm(Y, phys, T=T, return_all=True)
        out = {"output": J_final, "iterates": iterates}
        out.update(phys)
        return out if return_all else J_final

    @torch.no_grad()
    def restore(self, Y: torch.Tensor, T: int | None = None) -> torch.Tensor:
        self.eval()
        return self.forward(Y, T=T, return_all=False)
