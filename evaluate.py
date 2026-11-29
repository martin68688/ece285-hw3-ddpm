"""IS / FID of the trained DDPM against the real histopathology images.

The real set is split into two disjoint halves A and B. Generated images (as many
as one half) are compared with A, and B is compared with A as a real-vs-real
reference, so both FIDs use the same number of images.

--weights picks the raw model weights or the EMA copy stored in checkpoint.pt.
With a short run (25k steps) the EMA with decay 0.9999 still holds about 8% of
the random initialization, so the raw weights give much better samples.

Example:
    python evaluate.py --run runs/ddpm --weights model
"""
import argparse
import json
from pathlib import Path

import torch
from torchvision.utils import save_image

from data import load_cache
from ddpm import Diffusion, UNet
from metrics import fid_is


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/ddpm")
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--weights", choices=["model", "ema"], default="model")
    args = p.parse_args()

    device = torch.device("cuda")
    run = Path(args.run)
    cfg = json.load(open(run / "config.json"))
    images = load_cache(cfg["cache"])["images"]
    n, img_size = len(images), images.shape[-1]
    real = images.float() / 255

    model = UNet(ch=cfg["ch"], dropout=cfg["dropout"], img_size=img_size).to(device).eval()
    model.load_state_dict(torch.load(run / "checkpoint.pt", map_location=device)[args.weights])
    diffusion = Diffusion(T=cfg["T"], device=device)

    perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed + 100))
    half = n // 2
    real_a, real_b = real[perm[:half]], real[perm[half:2 * half]]

    g = torch.Generator(device=device).manual_seed(args.seed)
    fake = torch.cat([((diffusion.sample(model, min(args.batch_size, half - i), img_size, generator=g, device=device) + 1) / 2).cpu()
                      for i in range(0, half, args.batch_size)])
    torch.save((fake * 255).round().to(torch.uint8), run / f"generated_{args.weights}_uint8.pt")
    save_image(fake[:64], run / f"generated_{args.weights}_examples.png", nrow=8)
    save_image(real_b[:64], run / "real_examples.png", nrow=8)

    results = {"n_images": half, "weights": args.weights}
    results["generated"] = fid_is(fake, real_a, device)
    print("generated vs real A:", results["generated"], flush=True)
    results["real_vs_real"] = fid_is(real_b, real_a, device)
    print("real B vs real A:", results["real_vs_real"], flush=True)
    json.dump(results, open(run / f"metrics_{args.weights}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
