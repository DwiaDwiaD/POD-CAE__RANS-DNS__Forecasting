#!/usr/bin/env python3
"""Draw the three plain workflow diagrams used in the final report and slides."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "final_figures"
OUT.mkdir(exist_ok=True)
BLUE, GREY, GREEN = "#d6e6f5", "#e6e6e6", "#dff0d8"


def box(ax, x, y, w, h, text, color, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#333333", lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#333333"))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


# 1) POD vs CAE compression -------------------------------------------------------------
fig, ax = canvas(11, 3.4)
box(ax, 0.1, 1.2, 1.9, 1.0, "Flow snapshots\n(N, nx, ny, C)\ntrain / test split", GREY)
box(ax, 2.6, 2.1, 3.0, 0.95, "POD (baseline)\nmean removal + SVD on TRAIN only\nkeep r modes (99 % energy)", BLUE)
box(ax, 2.6, 0.35, 3.0, 0.95, "CAE (SciML)\nconv encoder -> latent z (dim d)\n-> conv decoder", GREEN)
box(ax, 6.2, 2.1, 2.1, 0.95, "project test\nsnapshots on modes", BLUE)
box(ax, 6.2, 0.35, 2.1, 0.95, "encode + decode\ntest snapshots", GREEN)
box(ax, 8.9, 1.2, 2.0, 1.0, "compare on TEST:\nrel. L2 error,\nper channel, storage", GREY)
arrow(ax, 2.0, 1.85, 2.6, 2.55); arrow(ax, 2.0, 1.55, 2.6, 0.85)
arrow(ax, 5.6, 2.57, 6.2, 2.57); arrow(ax, 5.6, 0.82, 6.2, 0.82)
arrow(ax, 8.3, 2.57, 8.9, 1.9); arrow(ax, 8.3, 0.82, 8.9, 1.5)
fig.savefig(OUT / "workflow_pod_vs_cae.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# 2) Square duct ----------------------------------------------------------------------------
fig, ax = canvas(11, 3.4)
box(ax, 0.1, 1.2, 2.1, 1.0, "RANS solution\nk-eps-phit-f, 96x96\n17 input channels", GREY)
box(ax, 2.8, 2.1, 3.2, 0.95, "Baseline: RANS used directly\num = Ux, vm = Uy, wm = Uz\nvv = k phit, TKE = k", BLUE)
box(ax, 2.8, 0.35, 3.2, 0.95, "SciML: three CAE variants\n1. direct   2. residual um\n3. residual um + multiscale loss", GREEN)
box(ax, 6.6, 0.35, 2.1, 0.95, "train on 11 Re\nselect on 2 Re\nrefit on 13 Re", GREEN)
box(ax, 9.0, 1.2, 1.9, 1.0, "compare with DNS\non 3 test Re:\n9 statistics + TKE", GREY)
arrow(ax, 2.2, 1.85, 2.8, 2.55); arrow(ax, 2.2, 1.55, 2.8, 0.85)
arrow(ax, 6.0, 0.82, 6.6, 0.82); arrow(ax, 8.7, 0.82, 9.0, 1.45)
arrow(ax, 6.0, 2.57, 9.0, 1.95)
fig.savefig(OUT / "workflow_duct.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# 3) Cylinder -------------------------------------------------------------------------------
fig, ax = canvas(11, 3.6)
box(ax, 0.1, 1.3, 1.8, 1.0, "Wake snapshots\nVx, Vy on 61x105\n40 Hz, 12 runs", GREY)
box(ax, 2.4, 1.3, 1.7, 1.0, "CAE encoder\n(train on 10 runs)", GREEN)
box(ax, 4.6, 1.3, 1.5, 1.0, "latent z(t)\n32 numbers", GREEN)
box(ax, 6.6, 2.25, 2.1, 1.0, "SciML: forced LSTM\nz(k+1) = z(k) + LSTM(z, y)\nclosed-loop training", GREEN)
box(ax, 6.6, 0.2, 2.1, 1.0, "Baseline: linear ARX\nz(k+1) = z(k) + W[z.., y..]\nridge least squares", BLUE)
box(ax, 9.2, 1.3, 1.7, 1.0, "CAE decoder\n-> forecast fields\n(test run A0p25_1)", GREY)
arrow(ax, 1.9, 1.8, 2.4, 1.8); arrow(ax, 4.1, 1.8, 4.6, 1.8)
arrow(ax, 6.1, 2.0, 6.6, 2.7); arrow(ax, 6.1, 1.6, 6.6, 0.75)
arrow(ax, 8.7, 2.7, 9.2, 2.0); arrow(ax, 8.7, 0.75, 9.2, 1.6)
ax.text(7.65, 1.72, "known input: cylinder motion y(t)", ha="center", fontsize=9, style="italic")
fig.savefig(OUT / "workflow_cylinder.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("saved to", OUT)
