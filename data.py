"""Histopathology images (Kaggle: rushilprajapati/data-final, data/Histopathology).

Every image is converted to RGB, resized so the shorter side equals `size`,
center-cropped to size x size, and cached as one uint8 tensor. Unreadable
files are skipped and counted.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def list_images(root):
    files = []
    for dirpath, _, names in os.walk(root):
        files += [str(Path(dirpath) / n) for n in names if n.lower().endswith(EXTS)]
    return sorted(files)


def load_one(args):
    path, size = args
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = size / min(w, h)
            im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
            w, h = im.size
            left, top = (w - size) // 2, (h - size) // 2
            return np.asarray(im.crop((left, top, left + size, top + size)), dtype=np.uint8)
    except Exception:
        return None


def build_cache(root, size, cache_path, workers=12):
    files = list_images(root)
    with ProcessPoolExecutor(workers) as pool:
        arrays = list(pool.map(load_one, [(f, size) for f in files], chunksize=32))
    keep = [i for i, a in enumerate(arrays) if a is not None]
    images = torch.from_numpy(np.stack([arrays[i] for i in keep])).permute(0, 3, 1, 2).contiguous()
    data = {"images": images, "files": [files[i] for i in keep], "skipped": len(files) - len(keep)}
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_path)
    return data


def load_cache(cache_path):
    return torch.load(cache_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="the Histopathology folder")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--out", default="cache/histo_64.pt")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    d = build_cache(args.root, args.size, args.out, args.workers)
    print(f"images={len(d['images'])} skipped={d['skipped']} shape={tuple(d['images'].shape)}")
