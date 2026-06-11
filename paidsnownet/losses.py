"""Training losses for PAID-SnowNet (Eq. 12 plus the physics-consistency term).

    L_total = sum_t w_t * L1(J^(t), gt)          (multi-scale deep supervision)
              + lam_p * L_perc(J^(T), gt)        (VGG-19 perceptual)
              + lam_e * L_edge(J^(T), gt)        (Sobel edge)
              + lam_phys * L_phys                (re-render consistency)

with w_t = 0.5^(T-t). The physics-consistency term re-renders the observation
from the restored image and the SPM physical maps and penalises deviation from
the input Y (this is the term ablated as "w/o physical constraints in loss").
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeLoss(nn.Module):
    """L1 between Sobel-gradient magnitudes of prediction and target."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        ky = kx.t().contiguous()
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def _sobel(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        kx = self.kx.repeat(c, 1, 1, 1)
        ky = self.ky.repeat(c, 1, 1, 1)
        gx = F.conv2d(x, kx, padding=1, groups=c)
        gy = F.conv2d(x, ky, padding=1, groups=c)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._sobel(pred), self._sobel(target))


class VGGPerceptualLoss(nn.Module):
    """VGG-19 feature-space L1 loss.

    ``pretrained=False`` builds the network with random weights so the repo
    imports and the smoke test run without any network download; set
    ``pretrained=True`` for real training.
    """

    def __init__(self, pretrained: bool = True, layers=(3, 8, 17, 26)):
        super().__init__()
        from torchvision.models import vgg19, VGG19_Weights

        weights = VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = vgg19(weights=weights).features
        self.slices = nn.ModuleList()
        prev = 0
        for l in layers:
            self.slices.append(nn.Sequential(*[vgg[i] for i in range(prev, l + 1)]))
            prev = l + 1
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std
        loss = 0.0
        x, y = pred, target
        for s in self.slices:
            x, y = s(x), s(y)
            loss = loss + F.l1_loss(x, y)
        return loss


def physics_consistency_loss(
    Y: torch.Tensor,
    J: torch.Tensor,
    phys: dict,
    detach_snow: bool = False,
) -> torch.Tensor:
    """|| tau*M*J + (1-M)*I_snow - Y ||_1  (re-render consistency).

    Unlike the SIRM data residual (where I_snow is detached for numerical
    stability), this loss keeps I_snow **attached** by default: it is the term
    that supervises the snow-presence map S and the ambient-illumination scalar
    so that the SPM produces a physically consistent decomposition.
    """
    tau, M, i_snow = phys["tau"], phys["M"], phys["I_snow"]
    if detach_snow:
        i_snow = i_snow.detach()
    rerender = tau * M * J + (1.0 - M) * i_snow
    return F.l1_loss(rerender, Y)


class PAIDLoss(nn.Module):
    def __init__(
        self,
        T: int = 3,
        lam_p: float = 0.5,
        lam_e: float = 0.1,
        lam_phys: float = 0.1,
        lam_mask: float = 0.0,
        perceptual_pretrained: bool = True,
    ):
        super().__init__()
        self.T = T
        self.lam_p = lam_p
        self.lam_e = lam_e
        self.lam_phys = lam_phys
        self.lam_mask = lam_mask
        self.edge = EdgeLoss()
        self.perc = VGGPerceptualLoss(pretrained=perceptual_pretrained) if lam_p > 0 else None

    def forward(self, out: dict, Y: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor | None = None):
        iterates = out["iterates"]
        T = len(iterates)
        # multi-scale deep supervision with exponential weights w_t = 0.5^(T-t)
        rec = 0.0
        for t, Jt in enumerate(iterates, start=1):
            w_t = 0.5 ** (T - t)
            rec = rec + w_t * F.l1_loss(Jt, gt)

        final = out["output"]
        terms = {"rec": rec}
        total = rec

        if self.perc is not None:
            p = self.perc(final.clamp(0, 1), gt)
            terms["perc"] = p
            total = total + self.lam_p * p

        e = self.edge(final, gt)
        terms["edge"] = e
        total = total + self.lam_e * e

        if self.lam_phys > 0:
            ph = physics_consistency_loss(Y, final, out)
            terms["phys"] = ph
            total = total + self.lam_phys * ph

        if self.lam_mask > 0 and mask is not None:
            mk = F.l1_loss(out["M"], mask)
            terms["mask"] = mk
            total = total + self.lam_mask * mk

        terms["total"] = total
        return total, terms
