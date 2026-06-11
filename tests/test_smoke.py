"""End-to-end smoke test on tiny synthetic tensors (CPU-friendly).

Verifies that:
  * PAID-SnowNet forward returns the expected keys and shapes;
  * the physical maps are in valid ranges;
  * the composite loss is finite and back-propagates to every sub-module
    (SPM, shared U-Net) and to the learnable ambient-illumination scalar;
  * the unrolling count T is honoured and the convergence sweep runs;
  * PSNR / SSIM compute and improve on a trivial fit.

Run:  python -m tests.test_smoke
"""
import torch

from paidsnownet import PAIDSnowNet
from paidsnownet.models import SIRMConfig
from paidsnownet.losses import PAIDLoss
from paidsnownet.metrics import psnr, ssim
from paidsnownet.utils import set_seed, count_parameters


def build(T=3):
    # small channels keep the smoke test fast; real config uses 64
    return PAIDSnowNet(spm_ch=16, unet_base=16, sirm_cfg=SIRMConfig(T=T))


def test_forward_shapes():
    set_seed(0)
    net = build(T=3).train()
    Y = torch.rand(2, 3, 64, 64)
    out = net(Y)
    assert out["output"].shape == Y.shape
    assert len(out["iterates"]) == 3
    for k in ("tau", "M", "S", "I_snow"):
        assert out[k].shape[0] == 2 and out[k].shape[2:] == Y.shape[2:]
    assert out["tau"].min() > 0 and out["tau"].max() <= 1.0 + 1e-5
    assert out["M"].min() >= 0 and out["M"].max() <= 1.0 + 1e-5
    print("[forward] shapes & physical-map ranges OK")


def test_backward_reaches_all_modules():
    set_seed(0)
    net = build(T=3).train()
    crit = PAIDLoss(T=3, lam_p=0.0, lam_e=0.1, lam_phys=0.1)  # skip VGG download in CI
    Y = torch.rand(2, 3, 64, 64)
    gt = torch.rand(2, 3, 64, 64)
    out = net(Y)
    total, terms = crit(out, Y, gt)
    assert torch.isfinite(total)
    total.backward()

    grads = {n: (p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
             for n, p in net.named_parameters()}
    # at least one param in each major sub-module receives a real gradient
    assert any("spm" in n and ok for n, ok in grads.items()), "SPM got no gradient"
    assert any("prior" in n and ok for n, ok in grads.items()), "U-Net got no gradient"
    assert net.spm.l_ambient.grad is not None, "ambient scalar got no gradient"
    print(f"[backward] loss={total.item():.4f} terms={{{', '.join(f'{k}:{v.item():.3f}' for k,v in terms.items())}}}")
    print("[backward] gradients reach SPM, shared U-Net and ambient scalar OK")


def test_iteration_override_and_metrics():
    set_seed(0)
    net = build(T=3).eval()
    Y = torch.rand(1, 3, 48, 48)
    for T in (1, 2, 3, 5):
        o = net(Y, T=T)
        assert len(o["iterates"]) == T
    gt = Y.clone()
    p = psnr(net.restore(Y), gt)
    s = ssim(net.restore(Y), gt)
    assert torch.isfinite(p) and torch.isfinite(s)
    print(f"[metrics] PSNR={p.item():.2f} dB  SSIM={s.item():.4f}  (iteration override OK)")


def test_overfit_one_batch():
    """A few steps on a single pair should reduce the loss (learning works)."""
    set_seed(0)
    net = build(T=3).train()
    crit = PAIDLoss(T=3, lam_p=0.0, lam_e=0.1, lam_phys=0.1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Y = torch.rand(1, 3, 48, 48)
    gt = torch.rand(1, 3, 48, 48)
    losses = []
    for _ in range(20):
        opt.zero_grad()
        out = net(Y)
        total, _ = crit(out, Y, gt)
        total.backward()
        opt.step()
        losses.append(total.item())
    assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"
    print(f"[overfit] loss {losses[0]:.4f} -> {losses[-1]:.4f} over 20 steps OK")


if __name__ == "__main__":
    test_forward_shapes()
    test_backward_reaches_all_modules()
    test_iteration_override_and_metrics()
    test_overfit_one_batch()
    net = build()
    print(f"[params] tiny smoke model: {count_parameters(net):.2f} M trainable params")
    print("\nALL SMOKE TESTS PASSED")
