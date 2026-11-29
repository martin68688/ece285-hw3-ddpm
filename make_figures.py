"""Figures for the report: training loss and real vs. generated examples.

Example:
    python make_figures.py --run runs/ddpm --out figures
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

C = {"main": "#E07B5A", "light": "#F3C3B3", "grid": "#D5D5D5"}
TEXT_WIDTH = 5.5  # inches, NeurIPS text width


def apply_style(font_size=7.5):
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "font.size": font_size,
        "axes.titlesize": font_size + 0.5, "axes.titleweight": "bold", "axes.titlepad": 2.5,
        "axes.labelsize": font_size, "axes.labelpad": 1.5,
        "xtick.labelsize": font_size - 1, "ytick.labelsize": font_size - 1,
        "legend.fontsize": font_size, "legend.frameon": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "lines.linewidth": 0.9,
    })


def style_ax(ax):
    """Boxed axes with a light dashed grid behind the data."""
    ax.grid(True, ls="--", lw=0.35, color=C["grid"])
    ax.set_axisbelow(True)


def smooth(x, k):
    return np.convolve(x, np.ones(k) / k, mode="valid")


def loss_figure(run, out, window=100):
    h = json.load(open(run / "history.json"))
    step, loss = np.array(h["step"]) / 1000, np.array(h["loss"])
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 1.2))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.85, bottom=0.29, wspace=0.25)
    for ax in axes:
        style_ax(ax)

    ax = axes[0]
    ax.plot(step, loss, color=C["light"], lw=0.4)
    ax.plot(step[window - 1:], smooth(loss, window), color=C["main"])
    ax.set(yscale="log", xlim=(0, step[-1]), xlabel="Training step (thousands)", ylabel="MSE loss",
           title="(a) Full run, log scale")

    ax = axes[1]
    keep = step >= 5
    ax.plot(step[window - 1:][keep[window - 1:]], smooth(loss, window)[keep[window - 1:]], color=C["main"])
    ax.set(xlim=(5, step[-1]), xlabel="Training step (thousands)", ylabel="MSE loss",
           title="(b) After warm-up, 1k-step average")
    fig.savefig(out / "loss_curves.pdf")
    plt.close(fig)


def sample_figure(run, out, ema_step):
    """Real images, final samples with raw and EMA weights, and EMA samples during training."""
    panels = [("real_examples.png", "(a) Real"),
              ("generated_model_examples.png", "(b) Raw weights, 25k"),
              ("generated_ema_examples.png", "(c) EMA weights, 25k"),
              (f"samples/step{ema_step:06d}.png", f"(d) EMA weights, {ema_step // 1000}k")]
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXT_WIDTH, TEXT_WIDTH / len(panels) * 0.5 + 0.18))
    fig.subplots_adjust(left=0.003, right=0.997, bottom=0.01, top=0.82, wspace=0.05)
    for ax, (f, title) in zip(axes, panels):
        img = np.asarray(Image.open(run / f).convert("RGB"))
        ax.imshow(img[: 2 * 66 + 2, : 4 * 66 + 2])  # top-left 2x4 tiles of the 8x8 grid
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
    fig.savefig(out / "samples.pdf", dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/ddpm")
    p.add_argument("--out", default="figures")
    p.add_argument("--ema-step", type=int, default=10000)
    args = p.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    loss_figure(run, out)
    sample_figure(run, out, args.ema_step)
    h = json.load(open(run / "history.json"))
    loss = np.array(h["loss"])
    summary = {w: json.load(open(run / f"metrics_{w}.json")) for w in ("model", "ema")}
    summary.update(loss_first_1k=float(loss[:100].mean()), loss_last_1k=float(loss[-100:].mean()))
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
