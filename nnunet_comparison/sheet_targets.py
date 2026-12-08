"""Per-patch geometric targets for papyrus sheets (labels: 0 background, 1 surface, 2 ignore).

All targets are computed on the CPU from the (augmented) label patch inside the
data-loader workers, so they cost no GPU memory:

* ``skeleton``  medial surface of every labelled sheet, tubed by ``tube`` voxels and
  clipped to the sheet (Skeleton Recall, Kirchhoff et al. ECCV 2024, adapted from
  tubular centrelines to sheet mid-surfaces).
* ``distance``  distance to the nearest mid-surface voxel, truncated at ``trunc`` and
  scaled to [0, 1].
* ``normal``    unit sheet normal from the structure tensor of the smoothed label
  (sign-free; the loss must be invariant to n -> -n).
* ``*_valid``   voxels where each target is trustworthy given the ignore label.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

SURFACE, IGNORE = 1, 2


def medial_surface(fg: np.ndarray) -> np.ndarray:
    """One-to-two voxel thick mid-surface of thin foreground sheets (EDT ridge)."""
    if not fg.any():
        return np.zeros_like(fg, dtype=bool)
    edt = ndi.distance_transform_edt(fg)
    ridge = fg & (edt >= ndi.maximum_filter(edt, size=3) - 0.5)
    return ridge


def sheet_targets(seg: np.ndarray, tube: int = 1, trunc: float = 8.0,
                  sigma_grad: float = 1.0, sigma_tensor: float = 2.0,
                  normal_band: float = 3.0) -> dict[str, np.ndarray]:
    seg = np.asarray(seg)
    fg = seg == SURFACE
    known = seg != IGNORE
    out: dict[str, np.ndarray] = {}

    skel = medial_surface(fg)
    if tube > 0 and skel.any():
        skel = ndi.binary_dilation(skel, iterations=tube) & fg
    out["skeleton"] = skel.astype(np.float32)

    shape = seg.shape
    if skel.any():
        dist = ndi.distance_transform_edt(~skel)
    else:
        dist = np.full(shape, np.inf)
    if (~known).any():
        dist_ignore = ndi.distance_transform_edt(known)
    else:
        dist_ignore = np.full(shape, np.inf)
    # The nearest true sheet could hide inside an ignore region: only trust the
    # distance where the nearest known sheet is closer than any ignore voxel, or
    # where the truncated value is reached before the ignore region begins.
    clipped = np.minimum(dist, trunc)
    out["distance"] = (clipped / trunc).astype(np.float32)
    out["distance_valid"] = (known & (np.minimum(dist, trunc) < dist_ignore)).astype(np.float32)

    normal = np.zeros((3,) + shape, dtype=np.float32)
    nvalid = np.zeros(shape, dtype=bool)
    if fg.any():
        band = known & (ndi.distance_transform_edt(~fg) <= normal_band)
        # Structure tensor at half resolution (2x2x2 mean pooling): ~8x cheaper, smoother normals.
        pad = [(0, s % 2) for s in shape]
        f = np.pad(fg.astype(np.float32), pad)
        h = tuple(s // 2 for s in f.shape)
        f = f.reshape(h[0], 2, h[1], 2, h[2], 2).mean((1, 3, 5))
        f = ndi.gaussian_filter(f, sigma_grad / 2)
        g = np.gradient(f)
        tensor = np.empty(h + (3, 3), dtype=np.float32)
        for i in range(3):
            for j in range(i, 3):
                t = ndi.gaussian_filter(g[i] * g[j], sigma_tensor / 2)
                tensor[..., i, j] = t
                tensor[..., j, i] = t
        band_h = np.pad(band, pad).reshape(h[0], 2, h[1], 2, h[2], 2).any((1, 3, 5))
        idx = np.nonzero(band_h)
        if idx[0].size:
            w, v = np.linalg.eigh(tensor[idx])
            n = v[..., :, -1]  # eigenvector of the largest eigenvalue = normal
            # Require a clearly planar neighbourhood (dominant eigenvalue).
            keep = (w[:, -1] > 2.0 * np.maximum(w[:, -2], 1e-12)) & (w[:, -1] > 1e-8)
            nh = np.zeros((3,) + h, dtype=np.float32)
            vh = np.zeros(h, dtype=bool)
            for c in range(3):
                nh[c][idx] = np.where(keep, n[:, c], 0.0)
            vh[idx] = keep
            up = lambda a: a.repeat(2, -3).repeat(2, -2).repeat(2, -1)[..., :shape[0], :shape[1], :shape[2]]
            normal = np.ascontiguousarray(up(nh))
            nvalid = up(vh) & band
    out["normal"] = normal
    out["normal_valid"] = nvalid.astype(np.float32)
    return out


AUX_CHANNELS = ("skeleton", "distance", "distance_valid", "normal_valid", "n0", "n1", "n2")


def pack(seg: np.ndarray, **kwargs) -> np.ndarray:
    """Stack the segmentation and all targets as float32 channels (seg first)."""
    t = sheet_targets(seg, **kwargs)
    return np.stack([seg.astype(np.float32), t["skeleton"], t["distance"], t["distance_valid"],
                     t["normal_valid"], t["normal"][0], t["normal"][1], t["normal"][2]])
