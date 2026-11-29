"""Figures for the report.

Figure 1: training loss (full run and after warm-up) and the distribution of mean pixel
values for real images and for samples from the raw and EMA weights.
Figure 2: real images next to samples from the raw and EMA weights.

Plotted numbers come from runs/ddpm/history.json, runs/ddpm/metrics_*.json and
runs/ddpm/brightness.csv. The CSV is built once from the cached real images and the
saved generated images (generated_*_uint8.pt), which are not in the repository.

Example:
    python make_figures.py --run runs/ddpm --cache cache/histo_64.pt --out figures
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

# Coral = raw weights (the final model), sky blue = EMA weights, grey = real images.
C = {"raw": "#E07B5A", "raw_light": "#F3C3B3", "ema": "#6A9FC8", "real": "#B5B5B5", "grid": "#D5D5D5"}
TEXT_WIDTH = 5.5  # inches, NeurIPS text width
SOURCES = [("real", "Real"), ("model", "Raw"), ("ema", "EMA")]
COLOR = {"real": C["real"], "model": C["raw"], "ema": C["ema"]}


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


def brightness_csv(run, cache):
    """Mean pixel value in [0, 1] of every real and generated image, one row per image."""
    path = run / "brightness.csv"
    if path.exists():
        return path
    import torch
    images = {"real": torch.load(cache)["images"]}
    images.update({w: torch.load(run / f"generated_{w}_uint8.pt") for w in ("model", "ema")})
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "mean_pixel"])
        for name, x in images.items():
            for v in (x.float() / 255).mean(dim=(1, 2, 3)).tolist():
                w.writerow([name, f"{v:.4f}"])
    return path


def read_brightness(path):
    rows = list(csv.DictReader(open(path)))
    return {s: np.array([float(r["mean_pixel"]) for r in rows if r["source"] == s]) for s, _ in SOURCES}


def loss_figure(run, out, brightness, window=100):
    h = json.load(open(run / "history.json"))
    step, loss = np.array(h["step"]) / 1000, np.array(h["loss"])
    avg, avg_step = smooth(loss, window), step[window - 1:]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 1.22))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.715, bottom=0.29, wspace=0.34)
    for ax in axes:
        style_ax(ax)

    ax = axes[0]
    ax.plot(step, loss, color=C["raw_light"], lw=0.4, label="Every 10 steps")
    ax.plot(avg_step, avg, color=C["raw"], label="1k-step average")
    ax.set(yscale="log", xlim=(0, step[-1]), xlabel="Training step (thousands)", ylabel="MSE loss",
           title="(a) Loss, full run")

    ax = axes[1]
    keep = avg_step >= 5
    ax.plot(avg_step[keep], avg[keep], color=C["raw"])
    ax.set(xlim=(5, step[-1]), xlabel="Training step (thousands)", title="(b) Loss after warm-up")

    ax = axes[2]
    bins = np.linspace(0, 1, 26)
    for s, name in SOURCES:
        x = brightness[s]
        kw = dict(bins=bins, weights=np.full(len(x), 1 / len(x)), label=name)
        if s == "real":
            ax.hist(x, color=COLOR[s], alpha=0.7, lw=0, **kw)
        else:
            ax.hist(x, histtype="step", color=COLOR[s], lw=1.0, **kw)
    ax.set(xlim=(0, 1), ylim=(1e-3, 1), yscale="log", xlabel="Mean pixel value of an image",
           ylabel="Fraction of images", title="(c) Image brightness")
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
    handles = [Patch(color=C["real"], alpha=0.7, lw=0), Line2D([], [], color=C["raw"], lw=1.0),
               Line2D([], [], color=C["ema"], lw=1.0)]
    third = axes[2].get_position()
    fig.legend(handles, [n for _, n in SOURCES], loc="lower center", ncol=3,
               bbox_to_anchor=((third.x0 + third.x1) / 2, 0.835), handlelength=1.2, columnspacing=0.8,
               handletextpad=0.4)

    left, right = axes[0].get_position(), axes[1].get_position()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=((left.x0 + right.x1) / 2, 0.835), handlelength=1.8, columnspacing=1.2,
               handletextpad=0.4)
    fig.savefig(out / "loss_curves.pdf")
    plt.close(fig)


def sample_figure(run, out, ema_step):
    """Real images, final samples with raw and EMA weights, and EMA samples during training."""
    panels = [("real_examples.png", "(a) Real images", C["real"]),
              ("generated_model_examples.png", "(b) Raw weights, 25k steps", C["raw"]),
              ("generated_ema_examples.png", "(c) EMA weights, 25k steps", C["ema"]),
              (f"samples/step{ema_step:06d}.png", f"(d) EMA weights, {ema_step // 1000}k steps", C["ema"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(TEXT_WIDTH, TEXT_WIDTH / len(panels) * 0.5 + 0.18))
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.012, top=0.82, wspace=0.05)
    for ax, (f, title, color) in zip(axes, panels):
        img = np.asarray(Image.open(run / f).convert("RGB"))
        ax.imshow(img[: 2 * 66 + 2, : 4 * 66 + 2])  # top-left 2x4 tiles of the 8x8 grid
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(1.2)
            sp.set_color(color)
    fig.savefig(out / "samples.pdf", dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/ddpm")
    p.add_argument("--cache", default=None, help="real-image cache; defaults to the one in config.json")
    p.add_argument("--out", default="figures")
    p.add_argument("--ema-step", type=int, default=10000)
    args = p.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = args.cache or json.load(open(run / "config.json"))["cache"]
    brightness = read_brightness(brightness_csv(run, cache))
    apply_style()
    loss_figure(run, out, brightness)
    sample_figure(run, out, args.ema_step)

    loss = np.array(json.load(open(run / "history.json"))["loss"])
    summary = {w: json.load(open(run / f"metrics_{w}.json")) for w in ("model", "ema")}
    summary.update(loss_first_1k=float(loss[:100].mean()), loss_last_1k=float(loss[-100:].mean()))
    summary["brightness"] = {s: {"n": len(x), "frac_above_0.95": float((x > 0.95).mean()),
                                 "frac_below_0.1": float((x < 0.1).mean())} for s, x in brightness.items()}
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
