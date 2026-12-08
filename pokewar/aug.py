"""GPU batch augmentation for 32x32 greyscale sprites.

The dataset is already augmented by its generator (flip, small rotation, scale, shift,
gaussian + salt-and-pepper noise, contrast, occasional cut-out), so these transforms
re-sample the same nuisance factors.
"""
import math

import torch
import torch.nn.functional as F


def random_affine(x, max_rot_deg, max_log_scale, max_shift_px):
    B, dev = x.shape[0], x.device
    u = lambda: torch.rand(B, device=dev) * 2 - 1
    ang = u() * math.radians(max_rot_deg)
    s = torch.exp(u() * max_log_scale)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack([
        torch.stack([cos * flip, -sin, u() * max_shift_px / 16], -1),
        torch.stack([sin * flip, cos, u() * max_shift_px / 16], -1),
    ], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def shift_flip(x, max_shift_px):
    """Integer shift + flip: keeps the pixel noise statistics exactly as in the data."""
    B, dev, p = x.shape[0], x.device, max_shift_px
    xp = F.pad(x, (p, p, p, p), mode="reflect")
    i = torch.randint(0, 2 * p + 1, (B,), device=dev)
    j = torch.randint(0, 2 * p + 1, (B,), device=dev)
    ar = torch.arange(32, device=dev)
    rows = (i[:, None] + ar)[:, :, None]
    cols = (j[:, None] + ar)[:, None, :]
    x = xp[torch.arange(B, device=dev)[:, None, None], 0, rows, cols].unsqueeze(1)
    flip = torch.rand(B, device=dev) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(-1), x)


def random_erase(x, p, max_frac=0.35):
    B, dev = x.shape[0], x.device
    h = (torch.rand(B, device=dev) * max_frac * 32).long() + 2
    w = (torch.rand(B, device=dev) * max_frac * 32).long() + 2
    top = (torch.rand(B, device=dev) * (32 - h)).long()
    left = (torch.rand(B, device=dev) * (32 - w)).long()
    ar = torch.arange(32, device=dev)
    box = (((ar[None] >= top[:, None]) & (ar[None] < (top + h)[:, None]))[:, :, None]
           & ((ar[None] >= left[:, None]) & (ar[None] < (left + w)[:, None]))[:, None, :])
    box = box & (torch.rand(B, device=dev) < p)[:, None, None]
    fill = torch.rand(B, 1, 1, 1, device=dev)
    return torch.where(box[:, None], fill, x)


class Augment:
    """uint8 [B,1,32,32] -> normalized float. strength scales every random transform."""

    def __init__(self, mean, std, strength=1.0, affine_p=0.7):
        self.mean, self.std, self.strength, self.affine_p = mean, std, strength, affine_p

    def __call__(self, x_uint8, train):
        x = x_uint8.float() / 255.0
        s = self.strength
        if train and s > 0:
            B, dev = x.shape[0], x.device
            use_affine = (torch.rand(B, device=dev) < self.affine_p)[:, None, None, None]
            x = torch.where(use_affine, random_affine(x, 20 * s, 0.15 * s, 3 * s), shift_flip(x, 3))
            c = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.25 * s)
            b = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.1 * s
            x = (x - 0.5) * c + 0.5 + b
            x = x + torch.randn_like(x) * (torch.rand(B, 1, 1, 1, device=dev) * 0.08 * s)
            x = random_erase(x.clamp(0, 1), 0.25 * s)
        return (x - self.mean) / self.std


def mixup_cutmix(x, y_soft, mixup_alpha, cutmix_alpha):
    """Per-batch: mixup, cutmix, or neither. y_soft is [B, C] probabilities."""
    choices = [k for k, a in (("mixup", mixup_alpha), ("cutmix", cutmix_alpha)) if a > 0]
    if not choices:
        return x, y_soft
    kind = choices[torch.randint(len(choices), (1,)).item()]
    perm = torch.randperm(x.shape[0], device=x.device)
    if kind == "mixup":
        lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().item()
        x = lam * x + (1 - lam) * x[perm]
    else:
        lam = torch.distributions.Beta(cutmix_alpha, cutmix_alpha).sample().item()
        r = math.sqrt(1 - lam)
        h, w = int(32 * r), int(32 * r)
        top, left = torch.randint(0, 32 - h + 1, (1,)).item(), torch.randint(0, 32 - w + 1, (1,)).item()
        x = x.clone()
        x[:, :, top:top + h, left:left + w] = x[perm, :, top:top + h, left:left + w]
        lam = 1 - h * w / 1024
    return x, lam * y_soft + (1 - lam) * y_soft[perm]
