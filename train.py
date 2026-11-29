"""Train a DDPM on 64x64 histopathology images.

Example:
    python data.py --root Histopathology --out cache/histo_64.pt
    python train.py --cache cache/histo_64.pt --out runs/ddpm --steps 25000
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from data import load_cache
from ddpm import Diffusion, UNet


def augment(x):
    """Random flips and 90-degree rotations; tissue patches have no canonical orientation."""
    b = x.shape[0]
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    k = torch.randint(0, 4, (b,), device=x.device)
    return torch.stack([torch.rot90(img, int(r), dims=(1, 2)) for img, r in zip(x, k)])


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm, 1 - decay)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="cache/histo_64.pt")
    p.add_argument("--out", default="runs/ddpm")
    p.add_argument("--steps", type=int, default=25000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=5000)
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--ch", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--sample-every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    out = Path(args.out); (out / "samples").mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=2)

    images = load_cache(args.cache)["images"].to(device)  # uint8, (N, 3, 64, 64)
    n, img_size = len(images), images.shape[-1]
    model = UNet(ch=args.ch, dropout=args.dropout, img_size=img_size).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = Diffusion(T=args.T, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    print(f"images={n} size={img_size} params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)

    hist = {"step": [], "loss": []}
    running, t0 = 0.0, time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (args.batch_size,), device=device)
        x0 = augment(images[idx].float() / 127.5 - 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = diffusion.loss(model, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        ema_update(ema, model, args.ema)
        running += loss.item()

        if step % 10 == 0:
            hist["step"].append(step); hist["loss"].append(running / 10)
            running = 0.0
        if step % 1000 == 0:
            print(f"step {step:6d} | loss {sum(hist['loss'][-100:]) / 100:.4f} | {time.time() - t0:.0f}s", flush=True)
        if step % args.sample_every == 0 or step == args.steps:
            g = torch.Generator(device=device).manual_seed(args.seed)
            x = diffusion.sample(ema, 64, img_size, generator=g, device=device)
            save_image((x + 1) / 2, out / "samples" / f"step{step:06d}.png", nrow=8)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict()}, out / "checkpoint.pt")
            json.dump(hist, open(out / "history.json", "w"))
    json.dump(hist, open(out / "history.json", "w"))


if __name__ == "__main__":
    main()
