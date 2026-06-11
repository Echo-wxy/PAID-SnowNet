"""Snow Iterative Restoration Module (SIRM), Methods Eq. 8-11.

Each iteration performs:
  1. data-fidelity + TV gradient   g^(t)            (physics.py)
  2. per-pixel AdaGrad accumulation G^(t) = G^(t-1) + (g^(t))^2
  3. physics-aware adaptive step    eta(p) = eta0 / (sqrt(G)+eps_a) * w(p),
                                     w(p) = aw*M + bw*tau + gw            (Eq. 10)
  4. gradient step + shared U-Net completion  J <- U(proj(J - eta*g))    (Eq. 11)

Design choices validated by external review (see README "Design notes"):

* ``tau``/``M``/``I_snow`` are produced once by the SPM module and treated as
  fixed maps inside the loop, so A^T = diag(tau*M).
* ``detach_G=True`` (default): the AdaGrad accumulator acts as a numerical
  preconditioner only — its history does not back-propagate — while the current
  gradient direction ``g`` *does* (so step-size modulation still trains tau/M).
  ``detach_G=False`` gives the strict fully-end-to-end variant (heavier, used as
  an ablation).
* Projection: during training the gradient step is left unclamped so gradients
  flow freely; the hard clamp to the valid range is applied only at inference
  (``project``), avoiding the zero-gradient saturation of in-loop hard clamping.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..physics import data_fidelity_gradient, tv_gradient


@dataclass
class SIRMConfig:
    T: int = 3                 # unrolling iterations at train/inference (Fig. 5 plateau)
    eta0: float = 0.1
    eps_a: float = 1e-8
    alpha_w: float = 0.5
    beta_w: float = 0.3
    gamma_w: float = 0.2
    lam1: float = 0.01         # anisotropic TV weight
    lam2: float = 0.001        # Charbonnier TV weight
    eps_c: float = 1e-3
    detach_G: bool = True      # recommended; False = strict end-to-end
    use_snow_residual: bool = True   # keep (1-M)*I_snow in the data residual
    detach_snow: bool = True


class SIRM(nn.Module):
    def __init__(self, prior: nn.Module, cfg: SIRMConfig | None = None):
        super().__init__()
        self.prior = prior                      # shared U-Net U(.; Theta)
        self.cfg = cfg or SIRMConfig()

    def project(self, J: torch.Tensor, hard: bool) -> torch.Tensor:
        """Hard clamp to [0, 1] only when requested (inference / metrics)."""
        return J.clamp(0.0, 1.0) if hard else J

    def forward(
        self,
        Y: torch.Tensor,
        phys: dict[str, torch.Tensor],
        T: int | None = None,
        return_all: bool = True,
    ):
        """Run the unrolled solver.

        Args:
            Y:    degraded input in [0, 1], shape (B, 3, H, W).
            phys: dict from SPM with keys 'tau', 'M', 'I_snow'.
            T:    override the iteration count (e.g. for the convergence study).
            return_all: also return the list of intermediate J^(t), t=1..T,
                used by the multi-scale supervision loss (Eq. 12).
        Returns:
            (J_final, [J^(1), ..., J^(T)])
        """
        cfg = self.cfg
        T = cfg.T if T is None else T
        tau, M = phys["tau"], phys["M"]
        i_snow = phys.get("I_snow") if cfg.use_snow_residual else None
        w = cfg.alpha_w * M + cfg.beta_w * tau + cfg.gamma_w   # (Eq. 10)

        J = Y.clone()
        G = torch.zeros_like(Y)        # per-pixel AdaGrad state, reset every forward
        iterates: list[torch.Tensor] = []

        for _ in range(T):
            g = data_fidelity_gradient(J, Y, tau, M, i_snow, detach_snow=cfg.detach_snow)
            g = g + tv_gradient(J, cfg.lam1, cfg.lam2, cfg.eps_c)

            g_sq = g.detach() ** 2 if cfg.detach_G else g ** 2
            G = G + g_sq
            eta = cfg.eta0 / (torch.sqrt(G) + cfg.eps_a) * w

            J = J - eta * g
            J = self.project(J, hard=not self.training)
            J = self.prior(J)                 # shared learned prior (Eq. 11)
            iterates.append(J)

        J_final = self.project(J, hard=not self.training)
        return (J_final, iterates) if return_all else J_final
