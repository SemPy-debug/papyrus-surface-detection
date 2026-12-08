"""GPU versions of the sheet targets in ``sheet_targets.py`` (labels: 0 background, 1 surface, 2 ignore).

The CPU targets cost ~4 s per 128^3 patch in the data-loader workers, which made the
auxiliary recipe about twice as slow per epoch as plain CE+Dice. Here the same targets are
computed from the level-0 label tensor inside the loss with pooling and separable
convolutions (a few milliseconds per batch), so the auxiliary recipe trains at the plain
recipe's speed.

Differences to the CPU reference (kept small on purpose, see tests/test_sheet_methods.py):
* distances use an octagonal metric (alternating 6- and 26-neighbourhood dilations) instead
  of the exact Euclidean transform;
* the structure tensor uses Gaussian kernels truncated at 3 sigma (scipy: 4 sigma) and
  replicate padding (scipy: reflect).
Voxels outside the patch are treated as unknown, not as background: erosions do not eat
into the sheet at the patch border.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

SURFACE, IGNORE = 1, 2


def _dilate(x: torch.Tensor, step: int = 1) -> torch.Tensor:
    """Binary/greyscale dilation of a (B,C,D,H,W) tensor; odd steps 26-, even steps 6-neighbourhood."""
    if step % 2:
        return F.max_pool3d(x, 3, 1, 1)
    a = F.max_pool3d(x, (3, 1, 1), 1, (1, 0, 0))
    b = F.max_pool3d(x, (1, 3, 1), 1, (0, 1, 0))
    c = F.max_pool3d(x, (1, 1, 3), 1, (0, 0, 1))
    return torch.maximum(torch.maximum(a, b), c)


def _erode(x: torch.Tensor, step: int = 1) -> torch.Tensor:
    return -_dilate(-x, step)


def medial_surface(fg: torch.Tensor, depth: int = 8) -> torch.Tensor:
    """Mid-surface of thin sheets: voxels whose (capped) depth inside the sheet is a local maximum."""
    d = fg.clone()
    e = fg
    for k in range(1, depth):
        e = _erode(e, k)
        d = d + e
    return fg * (d >= F.max_pool3d(d, 3, 1, 1) - 0.5).to(fg.dtype)


def truncated_distance(seed: torch.Tensor, trunc: int) -> torch.Tensor:
    """min(octagonal distance to the nearest seed voxel, trunc); trunc everywhere if no seed."""
    s = seed
    dist = 1.0 - s
    for k in range(1, int(trunc)):
        s = _dilate(s, k)
        dist = dist + (1.0 - s)
    return dist


def _gauss1d(sigma: float, device) -> torch.Tensor:
    r = max(1, int(3.0 * sigma + 0.5))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    k = _gauss1d(sigma, x.device)
    r = k.numel() // 2
    c = x.shape[1]
    for dim in range(3):
        shape = [c, 1, 1, 1, 1]
        shape[2 + dim] = k.numel()
        pad = [0] * 6
        pad[2 * (2 - dim)] = pad[2 * (2 - dim) + 1] = r  # F.pad lists the last dim first
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.reshape([1] + shape[1:]).expand(shape), groups=c)
    return x


def sheet_normals(fg: torch.Tensor, known: torch.Tensor, sigma_grad: float = 1.0, sigma_tensor: float = 2.0,
                  normal_band: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit sheet normal (B,3,D,H,W) from the structure tensor at half resolution, and its validity mask."""
    b, _, d, h, w = fg.shape
    pad = (0, w % 2, 0, h % 2, 0, d % 2)
    f = F.avg_pool3d(F.pad(fg, pad), 2)
    f = _blur(f, sigma_grad / 2)
    g0, g1, g2 = torch.gradient(f, dim=(2, 3, 4))
    comps = _blur(torch.cat([g0 * g0, g0 * g1, g0 * g2, g1 * g1, g1 * g2, g2 * g2], 1), sigma_tensor / 2)
    band = fg
    for k in range(1, normal_band + 1):
        band = _dilate(band, k)
    band = band * known
    band_h = F.max_pool3d(F.pad(band, pad), 2)[:, 0] > 0
    normal_h = torch.zeros((b, 3) + band_h.shape[1:], device=fg.device, dtype=torch.float32)
    valid_h = torch.zeros_like(band_h)
    idx = band_h.nonzero(as_tuple=True)
    if idx[0].numel():
        c = comps.permute(0, 2, 3, 4, 1)[idx]  # (N, 6)
        t = torch.stack([c[:, 0], c[:, 1], c[:, 2], c[:, 1], c[:, 3], c[:, 4], c[:, 2], c[:, 4], c[:, 5]], 1)
        evals, evecs = torch.linalg.eigh(t.view(-1, 3, 3))
        n = evecs[:, :, -1]  # eigenvector of the largest eigenvalue = normal
        keep = (evals[:, -1] > 2.0 * evals[:, -2].clamp_min(1e-12)) & (evals[:, -1] > 1e-8)
        n = n * keep[:, None]
        normal_h.permute(0, 2, 3, 4, 1)[idx] = n
        valid_h[idx] = keep
    up = lambda a: a.repeat_interleave(2, -3).repeat_interleave(2, -2).repeat_interleave(2, -1)[..., :d, :h, :w]
    normal = up(normal_h)
    valid = up(valid_h[:, None].float()) * band
    return normal, valid


@torch.no_grad()
def sheet_targets(seg: torch.Tensor, tube: int = 1, trunc: int = 8, sigma_grad: float = 1.0,
                  sigma_tensor: float = 2.0, normal_band: int = 3) -> dict[str, torch.Tensor]:
    """Targets for a (B,1,D,H,W) label tensor; every output is float32 (B,1,...) except normal (B,3,...)."""
    with torch.autocast(device_type=seg.device.type, enabled=False):
        seg = seg.float()
        fg = (seg == SURFACE).float()
        known = (seg != IGNORE).float()
        skel = medial_surface(fg)
        for k in range(tube):
            skel = _dilate(skel, 2 * (k + 1)) * fg  # 6-neighbourhood like scipy's binary_dilation
        dist = truncated_distance(skel, trunc)
        dist_ignore = truncated_distance(1.0 - known, trunc + 1)
        normal, nvalid = sheet_normals(fg, known, sigma_grad, sigma_tensor, normal_band)
        return {"skeleton": skel, "distance": dist / trunc,
                "distance_valid": known * (dist < dist_ignore).float(),
                "normal": normal, "normal_valid": nvalid, "known": known}
