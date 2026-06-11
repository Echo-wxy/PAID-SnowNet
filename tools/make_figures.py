"""Generate schematic diagrams for the README (no external image assets needed).

Run:  python tools/make_figures.py
Outputs PNGs into assets/.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets")
os.makedirs(ASSETS, exist_ok=True)

C_SPM = "#dbeafe"
C_SIRM = "#dcfce7"
C_UNET = "#fef9c3"
C_PHYS = "#fae8ff"
EDGE = "#334155"


def box(ax, x, y, w, h, text, color, fs=10):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                       linewidth=1.4, edgecolor=EDGE, facecolor=color)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#0f172a")


def arrow(ax, x1, y1, x2, y2, text=None, style="-|>"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                        linewidth=1.4, color=EDGE)
    ax.add_patch(a)
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=8.5, color="#475569")


# --------------------------------------------------------------------------- #
def fig_overview():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis("off")
    ax.set_title("PAID-SnowNet: SPM (physics encoder)  ->  SIRM (iterative decoder)",
                 fontsize=12, color="#0f172a")

    box(ax, 0.2, 1.4, 1.3, 0.8, "Snowy\ninput  Y", "#e2e8f0")
    box(ax, 1.9, 0.8, 2.2, 2.0, "SPM\nmulti-scale\n3x3 / 5x5 / 7x7\n+ softmax fusion", C_SPM, 9.5)
    box(ax, 4.5, 2.45, 1.7, 0.55, "tau (transmittance)", C_PHYS, 8.5)
    box(ax, 4.5, 1.75, 1.7, 0.55, "M (occlusion)", C_PHYS, 8.5)
    box(ax, 4.5, 1.05, 1.7, 0.55, "S -> I_snow", C_PHYS, 8.5)
    box(ax, 6.6, 0.8, 2.6, 2.0, "SIRM\nphysics-aware AdaGrad\n+ shared U-Net\n(T = 3 iterations)", C_SIRM, 9.5)
    box(ax, 9.5, 1.4, 1.3, 0.8, "Restored\noutput  J", "#e2e8f0")

    arrow(ax, 1.5, 1.8, 1.9, 1.8)
    arrow(ax, 4.1, 1.8, 4.5, 2.7)
    arrow(ax, 4.1, 1.8, 4.5, 2.0)
    arrow(ax, 4.1, 1.8, 4.5, 1.3)
    arrow(ax, 6.2, 2.7, 6.6, 2.2)
    arrow(ax, 6.2, 2.0, 6.6, 1.9)
    arrow(ax, 6.2, 1.3, 6.6, 1.6)
    arrow(ax, 1.5, 1.6, 6.6, 1.0, text="Y (data term)")
    arrow(ax, 9.2, 1.8, 9.5, 1.8)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "architecture.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_sirm_loop():
    fig, ax = plt.subplots(figsize=(10, 3.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.0); ax.axis("off")
    ax.set_title("One SIRM iteration (Eq. 8-11)", fontsize=12)

    box(ax, 0.2, 1.1, 1.6, 0.9, "J^(t)", "#e2e8f0")
    box(ax, 2.1, 1.0, 1.9, 1.1, "gradient g^(t)\n(data + TV)", C_SIRM, 9)
    box(ax, 4.3, 1.0, 1.9, 1.1, "AdaGrad step\nG += g^2;  eta", C_UNET, 9)
    box(ax, 6.5, 1.0, 1.6, 1.1, "J - eta*g", "#e2e8f0", 9)
    box(ax, 8.3, 1.0, 1.5, 1.1, "U-Net\nU(.;Theta)", C_UNET, 9)

    arrow(ax, 1.8, 1.55, 2.1, 1.55)
    arrow(ax, 4.0, 1.55, 4.3, 1.55)
    arrow(ax, 6.2, 1.55, 6.5, 1.55)
    arrow(ax, 8.1, 1.55, 8.3, 1.55)
    # feedback loop
    a = FancyArrowPatch((9.05, 1.0), (1.0, 0.6), connectionstyle="arc3,rad=0.25",
                        arrowstyle="-|>", mutation_scale=14, linewidth=1.4, color="#64748b")
    ax.add_patch(a)
    ax.text(5.0, 0.25, "J^(t+1)  ->  repeat for T iterations (weights shared)",
            ha="center", fontsize=9, color="#475569")
    ax.text(4.3, 2.35, "w(p) = alpha*M + beta*tau + gamma   (per-pixel step modulation)",
            ha="center", fontsize=8.5, color="#475569")
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "sirm_loop.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_spm():
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    ax.set_xlim(0, 8.5); ax.set_ylim(0, 3.2); ax.axis("off")
    ax.set_title("SPM multi-scale branches + adaptive fusion (Eq. 5)", fontsize=12)

    box(ax, 0.2, 1.3, 1.2, 0.7, "Y", "#e2e8f0")
    box(ax, 1.8, 2.25, 1.8, 0.65, "3x3 branch", C_SPM, 9)
    box(ax, 1.8, 1.4, 1.8, 0.65, "5x5 branch", C_SPM, 9)
    box(ax, 1.8, 0.55, 1.8, 0.65, "7x7 branch", C_SPM, 9)
    box(ax, 4.1, 1.4, 1.9, 0.7, "softmax fusion\n[a, b, g]", C_PHYS, 9)
    box(ax, 6.4, 1.3, 1.8, 0.9, "heads ->\ntau, M, S, sigma", C_SIRM, 9)

    arrow(ax, 1.4, 1.65, 1.8, 2.55)
    arrow(ax, 1.4, 1.65, 1.8, 1.7)
    arrow(ax, 1.4, 1.65, 1.8, 0.9)
    arrow(ax, 3.6, 2.55, 4.1, 1.9)
    arrow(ax, 3.6, 1.7, 4.1, 1.75)
    arrow(ax, 3.6, 0.9, 4.1, 1.6)
    arrow(ax, 6.0, 1.75, 6.4, 1.75)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "spm.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_overview()
    fig_sirm_loop()
    fig_spm()
    print("Wrote assets/architecture.png, assets/sirm_loop.png, assets/spm.png")
