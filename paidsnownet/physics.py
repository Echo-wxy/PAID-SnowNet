"""Physics operators for the unified snow-scene degradation model.

This module implements the operators that appear in the SIRM optimisation
problem (Eq. 7-10 of the paper):

    Y(p) = tau(p) * M(p) * J(p) + (1 - M(p)) * I_snow(p) + eps          (Eq. 4)

    min_J  1/2 ||A J - Y||^2 + lam1 ||grad_s J||_1
                             + lam2 sum_p phi(|grad_s J(p)|_2)          (Eq. 7)

with A = D_scatter o D_occlude, so that A J = (tau * M) (.) J  (element-wise).

Two design points (validated by external review, see README "Design notes"):

* ``tau``, ``M`` (and the snow-presence map ``S``) are estimated **once** from
  the degraded input by the SPM module and are treated as *fixed maps* inside
  the unrolled restoration loop. This keeps A^T = diag(tau*M) and avoids the
  chain-rule terms d(tau)/dJ, d(M)/dJ.
* The snow-radiance term ``(1 - M) * I_snow`` is kept **inside** the data
  residual (Eq. 4), which makes the optimisation objective consistent with the
  stated physical model rather than pushing the snow radiance entirely onto the
  learned U-Net prior. ``I_snow`` is detached in the residual by default so its
  estimation error does not back-propagate violently into the SPM module.

The discrete gradient ``grad_s`` and the divergence ``div`` form an exact
adjoint pair (``div = -grad^*``) so that ``<grad u, p> = -<u, div p>``. This is
asserted to machine precision in ``tests/test_adjoint.py``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "grad_x",
    "grad_y",
    "spatial_gradient",
    "divergence",
    "tv_gradient",
    "degrade",
    "data_fidelity_gradient",
]


# --------------------------------------------------------------------------- #
# Discrete spatial gradient (forward differences, Neumann boundary) and its
# negative adjoint (the divergence).
# --------------------------------------------------------------------------- #
def grad_x(u: torch.Tensor) -> torch.Tensor:
    """Forward horizontal difference. ``gx[..., j] = u[..., j+1] - u[..., j]``.

    The last column is set to zero (Neumann / no-flux boundary), which keeps the
    operator and its adjoint consistent.
    """
    gx = torch.zeros_like(u)
    gx[..., :, :-1] = u[..., :, 1:] - u[..., :, :-1]
    return gx


def grad_y(u: torch.Tensor) -> torch.Tensor:
    """Forward vertical difference. ``gy[..., i, :] = u[..., i+1, :] - u[..., i, :]``."""
    gy = torch.zeros_like(u)
    gy[..., :-1, :] = u[..., 1:, :] - u[..., :-1, :]
    return gy


def spatial_gradient(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the (horizontal, vertical) forward-difference gradient of ``u``."""
    return grad_x(u), grad_y(u)


def divergence(px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    """Discrete divergence, defined as ``-grad^*`` so that

        <grad u, (px, py)> = -<u, divergence(px, py)>.

    For the forward-difference gradient above the matching divergence uses
    backward differences with the standard boundary handling::

        div_x[..., j] =  px[..., 0]            if j == 0
                         px[..., j] - px[..., j-1]   if 0 < j < W-1
                        -px[..., W-2]          if j == W-1
    """
    dx = torch.zeros_like(px)
    # interior + right boundary handled by slicing
    dx[..., :, 1:] = px[..., :, 1:] - px[..., :, :-1]
    dx[..., :, 0] = px[..., :, 0]
    dx[..., :, -1] = -px[..., :, -2]

    dy = torch.zeros_like(py)
    dy[..., 1:, :] = py[..., 1:, :] - py[..., :-1, :]
    dy[..., 0, :] = py[..., 0, :]
    dy[..., -1, :] = -py[..., -2, :]
    return dx + dy


def tv_gradient(
    J: torch.Tensor,
    lam1: float = 0.01,
    lam2: float = 0.001,
    eps_c: float = 1e-3,
) -> torch.Tensor:
    """Variational gradient of the two regularisation terms in Eq. 7.

    Returns ``-lam1 * div(sign(grad J)) - lam2 * div(grad J / sqrt(|grad J|^2 + eps_c^2))``.

    * The first (anisotropic total-variation) term uses a component-wise sign.
    * The second (Charbonnier) term uses the per-pixel gradient magnitude as a
      shared denominator for the two components.
    """
    gx, gy = spatial_gradient(J)

    # anisotropic TV: component-wise sign
    g_tv1 = divergence(torch.sign(gx), torch.sign(gy))

    # Charbonnier smoothed isotropic TV: shared per-pixel magnitude
    mag = torch.sqrt(gx * gx + gy * gy + eps_c * eps_c)
    g_tv2 = divergence(gx / mag, gy / mag)

    return -lam1 * g_tv1 - lam2 * g_tv2


# --------------------------------------------------------------------------- #
# Degradation operator A = D_scatter o D_occlude and its data-fidelity gradient.
# --------------------------------------------------------------------------- #
def degrade(J: torch.Tensor, tau: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Apply A J = (tau * M) (.) J (element-wise scatter+occlude operator)."""
    return tau * M * J


def data_fidelity_gradient(
    J: torch.Tensor,
    Y: torch.Tensor,
    tau: torch.Tensor,
    M: torch.Tensor,
    I_snow: torch.Tensor | None = None,
    detach_snow: bool = True,
) -> torch.Tensor:
    """Gradient of 1/2 ||A J + b - Y||^2 w.r.t. J, where b = (1-M) * I_snow.

    With A = diag(tau * M) (and A^T = A), the residual is

        r = (tau*M) (.) J + (1 - M) (.) I_snow - Y

    and the gradient is ``A^T r = (tau*M) (.) r`` (Eq. 9). When ``I_snow`` is
    ``None`` the snow-radiance term is omitted (pure A J ~= Y model, available
    as an ablation).
    """
    c = tau * M
    r = c * J - Y
    if I_snow is not None:
        b = (1.0 - M) * I_snow
        if detach_snow:
            b = b.detach()
        r = r + b
    return c * r
