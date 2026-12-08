"""Fast Betti numbers in the official TopoScore convention, for screening postprocessing ideas.

The v15 scorer computes Betti matching on the inverted binary mask in 8 octant tiles: the foreground
forms a V-construction cubical complex (voxels are vertices; edges, squares and cubes enter when all
their voxels are foreground), so the foreground is 6-connected and the background 26-connected.
Per tile:  b0 = 6-connected foreground components,
           b2 = 26-connected background components that do not touch the tile border,
           b1 = b0 + b2 - chi,  chi = V - E + F - C  (Euler characteristic of the complex).
This gives the predicted / true feature counts (p_k, g_k) exactly, without the expensive matching,
so an operation can be screened in seconds; the final choice is always made with the official scorer.
"""
from __future__ import annotations

import cc3d
import numpy as np


def _axis_cuts(n: int, parts: int = 2):
    parts = max(1, min(parts, n if n > 0 else 1))
    base, extra = divmod(n, parts)
    cuts, start = [], 0
    for i in range(parts):
        end = start + base + (1 if i < extra else 0)
        cuts.append((start, end))
        start = end
    return cuts


def octants(shape):
    """The scorer's 2x2x2 tiling (sizes differ by at most one voxel)."""
    return [(slice(z0, z1), slice(y0, y1), slice(x0, x1))
            for z0, z1 in _axis_cuts(shape[0]) for y0, y1 in _axis_cuts(shape[1]) for x0, x1 in _axis_cuts(shape[2])]


def euler_v(fg: np.ndarray) -> int:
    """Euler characteristic of the V-construction cubical complex of a boolean volume."""
    fg = np.ascontiguousarray(fg, dtype=bool)
    v = int(fg.sum())
    e = int((fg[1:] & fg[:-1]).sum() + (fg[:, 1:] & fg[:, :-1]).sum() + (fg[:, :, 1:] & fg[:, :, :-1]).sum())
    sz = fg[1:] & fg[:-1]          # pairs along z
    sy = fg[:, 1:] & fg[:, :-1]    # pairs along y
    f = int((sz[:, 1:] & sz[:, :-1]).sum()        # squares in the z-y plane
            + (sz[:, :, 1:] & sz[:, :, :-1]).sum()  # z-x plane
            + (sy[:, :, 1:] & sy[:, :, :-1]).sum())  # y-x plane
    szy = sz[:, 1:] & sz[:, :-1]
    c = int((szy[:, :, 1:] & szy[:, :, :-1]).sum())
    return v - e + f - c


def betti(fg: np.ndarray, essential: bool = True) -> tuple[int, int, int]:
    """(b0, b1, b2) of the foreground complex. The scorer's persistence pairs omit the one essential
    0-class (the component that never dies), so by default b0 is reported as components - 1."""
    fg = np.ascontiguousarray(fg, dtype=bool)
    if not fg.any():
        return 0, 0, 0
    b0 = int(cc3d.connected_components(fg, connectivity=6, return_N=True)[1])
    lab, n = cc3d.connected_components(~fg, connectivity=26, return_N=True)
    border = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                       lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    b2 = int(n) - int((border > 0).sum())
    b1 = b0 + b2 - euler_v(fg)
    return (b0 - 1 if essential else b0), b1, b2


def betti_tiles(mask: np.ndarray, label: np.ndarray | None = None) -> np.ndarray:
    """Sum over the scorer's octant tiles of (b0, b1, b2); ignored voxels (label 2) count as background."""
    fg = mask.astype(bool)
    if label is not None:
        fg = fg & (label != 2)
    return np.sum([betti(fg[s]) for s in octants(fg.shape)], axis=0)


def topo_f1_upper(p: np.ndarray, g: np.ndarray, weights=(0.34, 0.33, 0.33)) -> float:
    """TopoScore if every predicted feature that could match did (m = min(p, g)): an optimistic bound
    that still shows how strongly spurious features (p > g) and active empty dimensions cost."""
    vals, ws = [], []
    for k in range(3):
        if p[k] + g[k] == 0:
            continue
        f1 = 2.0 * min(p[k], g[k]) / (p[k] + g[k]) if g[k] else 0.5 / (p[k] + g[k] + 0.5)
        vals.append(f1)
        ws.append(weights[k])
    if not vals:
        return 1.0
    ws = np.array(ws) / np.sum(ws)
    return float(np.dot(ws, vals))
