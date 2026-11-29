"""Inception Score and FID with PyTorch-Ignite, following
https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/

Images in [0, 1] get the blog's per-image PIL bilinear resize to 299x299.
Ignite's default FID() compares 1000-d class probabilities; we also report FID
on the 2048-d pool3 features of the same torchvision InceptionV3.
"""
import PIL.Image as Image
import torch
from ignite.engine import Engine
from ignite.metrics import FID, InceptionScore
from ignite.metrics.gan.utils import InceptionModel
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms


def interpolate(batch):
    arr = []
    for img in batch:
        pil_img = transforms.ToPILImage()(img)
        resized_img = pil_img.resize((299, 299), Image.BILINEAR)
        arr.append(transforms.ToTensor()(resized_img))
    return torch.stack(arr)


def fid_is(fake, real, device, batch_size=200, pool3_only=False):
    """fake, real: equal-length (N, 3, H, W) float tensors in [0, 1] on the CPU."""
    metrics = {"fid2048": FID(num_features=2048, feature_extractor=InceptionModel(return_features=True, device=device),
                              device=device)}
    if not pool3_only:
        metrics["fid"] = FID(device=device)
        metrics["is"] = InceptionScore(device=device, output_transform=lambda x: x[0])

    def evaluation_step(engine, batch):
        fake_b, real_b = batch
        return interpolate(fake_b).to(device), interpolate(real_b).to(device)

    evaluator = Engine(evaluation_step)
    for name, m in metrics.items():
        m.attach(evaluator, name)
    state = evaluator.run(DataLoader(TensorDataset(fake, real), batch_size=batch_size), max_epochs=1)
    return {k: float(v) for k, v in state.metrics.items()}


@torch.no_grad()
def generate(G, n, device, batch_size=500, seed=0):
    """n generated images in [0, 1] on the CPU."""
    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for i in range(0, n, batch_size):
        z = torch.randn(min(batch_size, n - i), G.nz, 1, 1, device=device, generator=g)
        out.append(((G(z) + 1) / 2).clamp(0, 1).cpu())
    return torch.cat(out)
