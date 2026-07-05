# PAID-SnowNet

**A Physics-Aware Iterative Desnowing Network with Spatially Adaptive Gradient Optimization**

PAID-SnowNet couples an explicit physics-based degradation model with an
unrolled, physics-constrained iterative solver for single-image snow removal.
The **SPM** module (encoder) decomposes the snow-scene degradation into
wavelength-dependent scattering, soft occlusion, and blur and produces the
physical maps `tau` (transmittance), `M` (occlusion), and `S -> I_snow` (snow
radiance). The **SIRM** module (decoder) then recovers the clean image by
alternating a physics-aware AdaGrad gradient step with a shared U-Net deep prior.

<p align="center"><img src="assets/architecture.png" width="95%"></p>

---

## Highlights

- **Faithful, runnable reference implementation** of every component in the
  paper: SPM multi-scale branches + adaptive fusion (Eq. 5), the physics
  degradation operator and its gradient (Eq. 4, 7, 9), physics-aware per-pixel
  AdaGrad step modulation (Eq. 8, 10), the unrolled U-Net completion (Eq. 11),
  and the multi-term loss (Eq. 12).
- **Self-contained** — pure PyTorch, no compiled CUDA ops, `pip install` and run.
- **Verified** — a numerical adjoint test for the gradient/divergence pair and
  an end-to-end CPU smoke test ship with the repo (`tests/`).
- **Honest reporting** — the code computes real metrics from real runs; no
  pre-baked result numbers are shipped (see *A note on the reported numbers*).

## Method at a glance

### Unified degradation model (Eq. 4)

```
Y(p) = tau(p) * M(p) * J(p) + (1 - M(p)) * I_snow(p) + eps
```

`Y` is the snowy observation, `J` the latent clean image, `tau` the
scattering-induced transmittance, `M` the soft occlusion mask, and
`I_snow = rho_s * L_ambient * S` the snow radiance (`rho_s ~= 0.9`).

### SPM — Snow Physics Modeling

<p align="center"><img src="assets/spm.png" width="78%"></p>

Three convolutional branches (`3x3 / 5x5 / 7x7`, each Conv→ReLU→BN) extract
features at small/medium/large receptive fields; softmax attention weights
`[alpha, beta, gamma]` fuse them (Eq. 5), and lightweight heads regress
`tau, M, S` and the PSF spread `sigma`.

### SIRM — Snow Iterative Restoration Module

<p align="center"><img src="assets/sirm_loop.png" width="90%"></p>

Each of `T = 3` iterations computes the data-fidelity + TV gradient `g`,
accumulates the per-pixel AdaGrad state `G += g^2`, forms the physics-aware step
`eta(p) = eta0 / (sqrt(G) + eps_a) * w(p)` with `w(p) = alpha_w*M + beta_w*tau +
gamma_w` (Eq. 10), takes the gradient step, and applies the **shared** U-Net
prior `J <- U(J - eta*g; Theta)` (Eq. 11).

## Installation

```bash
git clone <your-repo-url> PAID-SnowNet && cd PAID-SnowNet
python -m venv venv && source venv/bin/activate          # optional
pip install -r requirements.txt
pip install -e .                                          # optional, for `import paidsnownet`
```

Tested with Python 3.9–3.12 and PyTorch ≥ 2.0 (the paper used PyTorch 2.5.1 /
CUDA 12.4 on an NVIDIA RTX 4090).

## Data preparation

This project uses **Snow100K** (Liu et al., 2018, IEEE TIP), available at
<https://sites.google.com/view/yunfuliu/desnownet>. Cross-dataset evaluation
also uses CSD (Chen et al., ICCV 2021), SRRS (Chen et al., ECCV 2020), and
RealSnow (Wang et al., 2024). All datasets are obtained from their original
publications; no data are redistributed by this repository.

Use the paired layout (matches the public Snow100K / GridFormer release); pairs
are matched by file name. See `datasets/README.md` for full details.

```
datasets/Snow100K/train/gt/        datasets/Snow100K/train/synthetic/
datasets/Snow100K-S/gt/  -S/synthetic/        # small-snow test split (also -M, -L)
datasets/CSD/Test/  datasets/SRRS/Test/  datasets/RealSnow/   # cross-dataset
```

Edit the paths in `configs/snow100k.yaml`.

## Quick start

```bash
# 0) sanity checks (CPU, seconds)
python -m tests.test_adjoint
python -m tests.test_smoke

# 1) train (defaults follow the paper: 200 epochs, Adam 1e-4, cosine, seed 42)
python -m scripts.train --config configs/snow100k.yaml

# 2) evaluate PSNR / SSIM / LPIPS / Edge-Preservation
python -m scripts.test --config configs/snow100k.yaml \
    --ckpt experiments/paidsnownet_snow100k/best.pth \
    --data datasets/Snow100K-L --save results/Snow100K-L --lpips

# 3) cross-dataset generalization (Table 2a)
python -m scripts.eval_cross_dataset --config configs/snow100k.yaml \
    --ckpt experiments/paidsnownet_snow100k/best.pth \
    --datasets datasets/CSD/Test datasets/SRRS/Test

# 4) downstream tasks (Table 2b): detection + segmentation (pseudo-label protocol)
pip install ultralytics
python -m scripts.eval_downstream --config configs/snow100k.yaml \
    --ckpt experiments/.../best.pth --data datasets/Snow100K-S --task detection

# 5) convergence study (Fig. 5): metrics vs. iteration count T
python -m scripts.plot_convergence --config configs/snow100k.yaml \
    --ckpt experiments/.../best.pth --data datasets/Snow100K-S

# 6) robustness (Supp. Table S5): Gaussian noise + extra snow coverage
python -m scripts.robustness --config configs/snow100k.yaml \
    --ckpt experiments/.../best.pth --data datasets/Snow100K-S
```

Append `--cpu` to any script to force CPU (useful for a quick local check).

## Model size presets

The paper describes a "4-layer U-Net with 64 base channels". That architecture
is light; the headline 45.2 M / 168 GFLOPs corresponds to a wider configuration.
Both are provided via `model.preset` in the config (measured with `thop`):

| preset        | spm_ch | unet_base | params  | notes                              |
|---------------|:------:|:---------:|:-------:|------------------------------------|
| `default`     | 64     | 64        | ~8.1 M  | faithful to the described U-Net    |
| `paper_scale` | 128    | 152       | ~45.0 M | matches the reported budget        |
| `custom`      | —      | —         | —       | set `spm_ch` / `unet_base` yourself |

`scripts/train.py` prints the exact trainable parameter count at startup.

## Reproducibility

`seed: 42` is set across `random`, `numpy`, and `torch`. Default training
matches the paper (200 epochs, Adam `lr=1e-4`, CosineAnnealing, batch 32,
`256x256` random crops with flips, `T=3`). Note that exact metric values still
depend on hardware, cuDNN nondeterminism, and the precise Snow100K split.

## Design notes (transparency)

A few points in the SIRM formulation were under-specified in the paper text;
the choices made here were validated by external review and are documented so
results are reproducible and the design is auditable.

- **`tau`, `M` are fixed maps inside the unrolled loop.** They are estimated
  once by SPM from the input `Y`, so `A^T = diag(tau*M)` and the data-fidelity
  gradient is exactly `tau*M (.) (tau*M (.) J - Y)` (no chain-rule terms from
  re-estimating the maps each step). `tests/test_adjoint.py` confirms the
  gradient/divergence operators are an exact adjoint pair (error `0`).
- **Snow radiance stays in the data residual.** `(1-M)*I_snow` is kept inside
  the residual (consistent with Eq. 4) rather than pushed entirely onto the
  U-Net. Inside the SIRM gradient it is *detached* (numerical stability); the
  **physics-consistency loss keeps it attached**, which is what supervises `S`
  and the ambient scalar.
- **AdaGrad accumulator `G` is detached** (default): it acts as a per-pixel
  preconditioner whose history does not back-propagate, while the gradient
  direction `g` does — so step-size modulation still trains `tau`/`M`. Set
  `sirm.detach_G: false` for the strict fully-end-to-end variant.
- **`G` is reset every forward pass** (it is an inner-loop state for the current
  image, not an optimizer state across batches).
- **Projection.** During training the gradient step is unclamped so gradients
  flow freely; the hard clamp to `[0,1]` is applied only at inference, avoiding
  the zero-gradient saturation of in-loop hard clamping.

## A note on the reported numbers

This repository is a faithful, runnable implementation of the **method**. It
does **not** ship any pre-computed result files or training logs claiming the
paper's specific numbers (e.g. 30.85 dB). Reproducing the reported tables
requires training on Snow100K with the provided config; the scripts then output
the real metrics you obtain. The downstream segmentation script defaults to
torchvision DeepLabV3+ weights (COCO-VOC) rather than the Cityscapes weights
named in the paper, because the latter are not publicly redistributable; pass
`--seg_weights` to match the paper exactly.

## Repository structure

```
paidsnownet/
  physics.py            # grad/div adjoint pair, TV gradient, degradation operator
  models/spm.py         # Snow Physics Modeling
  models/sirm.py        # physics-aware AdaGrad unrolling (+ SIRMConfig)
  models/unet.py        # shared 4-level U-Net prior
  models/paidsnownet.py # SPM -> SIRM assembly
  losses.py             # multi-scale L1 + VGG perceptual + Sobel edge + physics
  metrics.py            # PSNR / SSIM / LPIPS / FID / Edge-Preservation
  data/snow_dataset.py  # paired Snow100K/CSD/SRRS/RealSnow loader
  build.py utils.py
configs/snow100k.yaml   scripts/   tools/make_figures.py   tests/   assets/
```

## Tests

```bash
python -m tests.test_adjoint   # grad/div adjoint identity (machine precision)
python -m tests.test_smoke     # forward/backward/iteration/metrics/overfit
```

## Citation

```bibtex
@article{paidsnownet2026,
  title   = {PAID-SnowNet: a physics-aware iterative desnowing network with
             spatially adaptive gradient optimization},
  author  = {Zhou, Yilang and Wang, Yifan and Song, Junhao and Wang, Yixin},
  year    = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
