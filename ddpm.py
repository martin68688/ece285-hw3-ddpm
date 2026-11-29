"""Denoising diffusion probabilistic model (DDPM) with a U-Net noise predictor.

Forward process: q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I) with a linear
beta schedule. The U-Net predicts the added noise eps; the loss is
E ||eps - eps_theta(x_t, t)||^2. Sampling runs the ancestral reverse process
for all T steps with sigma_t^2 = beta_t.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Sinusoidal embedding of integer timesteps, (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, dropout):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(tdim, cout)
        self.norm2 = nn.GroupNorm(32, cout)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return x + self.proj(out.transpose(1, 2).reshape(b, c, h, w))


class UNet(nn.Module):
    """U-Net in the style of Ho et al. (2020): residual blocks, self-attention at 16x16."""

    def __init__(self, ch=128, ch_mult=(1, 2, 2, 2), num_res=2, attn_res=(16,), dropout=0.1, img_size=64):
        super().__init__()
        self.ch = ch
        tdim = ch * 4
        self.temb = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.conv_in = nn.Conv2d(3, ch, 3, padding=1)

        self.down = nn.ModuleList()
        chans, cur, res = [ch], ch, img_size
        for i, m in enumerate(ch_mult):
            for _ in range(num_res):
                blocks = [ResBlock(cur, ch * m, tdim, dropout)]
                cur = ch * m
                if res in attn_res:
                    blocks.append(AttnBlock(cur))
                self.down.append(nn.ModuleList(blocks))
                chans.append(cur)
            if i != len(ch_mult) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(cur, cur, 3, stride=2, padding=1)]))
                chans.append(cur)
                res //= 2

        self.mid = nn.ModuleList([ResBlock(cur, cur, tdim, dropout), AttnBlock(cur), ResBlock(cur, cur, tdim, dropout)])

        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(ch_mult))):
            for _ in range(num_res + 1):
                blocks = [ResBlock(cur + chans.pop(), ch * m, tdim, dropout)]
                cur = ch * m
                if res in attn_res:
                    blocks.append(AttnBlock(cur))
                self.up.append(nn.ModuleList(blocks))
            if i != 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"),
                                              nn.Conv2d(cur, cur, 3, padding=1)]))
                res *= 2

        self.norm_out = nn.GroupNorm(32, cur)
        self.conv_out = nn.Conv2d(cur, 3, 3, padding=1)

    @staticmethod
    def _run(blocks, h, temb):
        for b in blocks:
            h = b(h, temb) if isinstance(b, ResBlock) else b(h)
        return h

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.ch))
        h = self.conv_in(x)
        hs = [h]
        for blocks in self.down:
            h = self._run(blocks, h, temb)
            hs.append(h)
        h = self._run(self.mid, h, temb)
        for blocks in self.up:
            if isinstance(blocks[0], ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            h = self._run(blocks, h, temb)
        return self.conv_out(F.silu(self.norm_out(h)))


class Diffusion:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device="cuda"):
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        self.alphas = 1 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)
        to = lambda x: x.float().to(device)
        self.sqrt_abar, self.sqrt_1m_abar = to(self.abar.sqrt()), to((1 - self.abar).sqrt())
        self.coef_eps = to(self.betas / (1 - self.abar).sqrt())
        self.sqrt_recip_alpha = to(1 / self.alphas.sqrt())
        self.sigma = to(self.betas.sqrt())

    def q_sample(self, x0, t, noise):
        return self.sqrt_abar[t][:, None, None, None] * x0 + self.sqrt_1m_abar[t][:, None, None, None] * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    @torch.no_grad()
    def sample(self, model, n, img_size=64, generator=None, device="cuda"):
        """Ancestral sampling over all T steps; returns images in [-1, 1]."""
        x = torch.randn(n, 3, img_size, img_size, device=device, generator=generator)
        for i in reversed(range(self.T)):
            t = torch.full((n,), i, device=device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                eps = model(x, t).float()
            x = self.sqrt_recip_alpha[i] * (x - self.coef_eps[i] * eps)
            if i > 0:
                x = x + self.sigma[i] * torch.randn(x.shape, device=device, generator=generator)
        return x.clamp(-1, 1)
