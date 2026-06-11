"""Numerical check that ``divergence == -grad^*`` (the reviewer-flagged sign trap).

Run with:  python -m tests.test_adjoint   (from the repo root)
or:        pytest tests/test_adjoint.py
"""
import torch

from paidsnownet.physics import spatial_gradient, divergence, tv_gradient


def test_grad_div_adjoint():
    torch.manual_seed(0)
    B, C, H, W = 2, 3, 17, 23  # deliberately non-square, odd sizes
    u = torch.randn(B, C, H, W, dtype=torch.float64)
    px = torch.randn(B, C, H, W, dtype=torch.float64)
    py = torch.randn(B, C, H, W, dtype=torch.float64)

    gx, gy = spatial_gradient(u)
    lhs = (gx * px + gy * py).sum()          # <grad u, p>
    rhs = -(u * divergence(px, py)).sum()    # -<u, div p>

    err = (lhs - rhs).abs().item()
    assert err < 1e-8, f"adjoint identity violated: |<grad u,p> + <u,div p>| = {err}"
    return err


def test_tv_gradient_runs():
    J = torch.randn(1, 3, 16, 16, dtype=torch.float64, requires_grad=True)
    g = tv_gradient(J, lam1=0.01, lam2=0.001)
    assert g.shape == J.shape
    # the Charbonnier-smoothed objective is differentiable; gradient is finite
    assert torch.isfinite(g).all()


if __name__ == "__main__":
    e = test_grad_div_adjoint()
    print(f"[adjoint] |<grad u, p> + <u, div p>| = {e:.3e}  -> OK")
    test_tv_gradient_runs()
    print("[tv] tv_gradient runs and is finite -> OK")
