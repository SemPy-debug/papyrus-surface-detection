"""Topology repair operations for thin-sheet masks, aimed at the official TopoScore convention
(6-connected foreground, 26-connected background): spurious holes in sheets are dim-1 features and
spurious face-disconnected fragments are dim-0 features. Every operation only adds voxels where the
network probability supports it (p_min), or removes whole small components, so true structure is kept.
"""
from __future__ import annotations

import cc3d
import numpy as np
from scipy import ndimage as ndi

_BG8 = np.ones((3, 3), bool)  # background is 8-connected in a slice when the foreground is 4-connected


def fill_holes_2d(mask: np.ndarray, prob: np.ndarray, max_area: int = 64, p_min: float = 0.0,
                  axes=(0, 1, 2)) -> np.ndarray:
    """Fill background regions enclosed by the sheet in axis-aligned slices (pinholes and small holes).

    A hole is kept only if its area is <= max_area and its mean probability is >= p_min, so the gap
    between two neighbouring sheets (large, near-zero probability) is not filled."""
    out = mask.astype(bool).copy()
    for ax in axes:
        m = np.moveaxis(out, ax, 0)
        pr = np.moveaxis(prob, ax, 0)
        for i in range(m.shape[0]):
            sl = m[i]
            if not sl.any():
                continue
            holes = ndi.binary_fill_holes(sl, structure=_BG8) & ~sl
            if not holes.any():
                continue
            lab, n = ndi.label(holes, structure=_BG8)
            idx = np.arange(1, n + 1)
            area = ndi.sum_labels(np.ones_like(lab), lab, idx)
            mean_p = ndi.mean(pr[i], lab, idx) if p_min > 0 else np.ones(n)
            keep = idx[(area <= max_area) & (mean_p >= p_min)]
            if keep.size:
                sl |= np.isin(lab, keep)
    return out


def close_gated(mask: np.ndarray, prob: np.ndarray, p_min: float = 0.2, cube: bool = False) -> np.ndarray:
    """Morphological closing, adding only voxels whose probability is at least p_min."""
    st = np.ones((3, 3, 3), bool) if cube else ndi.generate_binary_structure(3, 1)
    closed = ndi.binary_closing(mask, structure=st)
    return mask.astype(bool) | (closed & (prob >= p_min))


def remove_small_6cc(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Drop face-connected components smaller than min_size voxels."""
    if min_size <= 0 or not mask.any():
        return mask.astype(bool)
    return cc3d.dust(np.ascontiguousarray(mask, dtype=bool), threshold=min_size, connectivity=6, in_place=False)


def _component_b1(crop: np.ndarray) -> int:
    """b1 of a (padded) single-component crop in the scorer's convention (b0 counted as 1)."""
    from nnunet_comparison.topo_proxy import betti
    b0, b1, b2 = betti(crop, essential=False)
    return b1


def _tile_fill(coords: np.ndarray, flat: float, max_hole: int):
    """Hole-filling voxels for one sheet patch (coords: (N,3) ints, crop frame), or None.

    The patch is projected along the axis closest to its PCA normal; enclosed footprint holes up to
    max_hole pixels get linearly interpolated heights, rasterised as a face-connected membrane (each hole
    pixel spans the height range to its 4-neighbours, so the fill has no diagonal-only steps)."""
    from scipy.interpolate import griddata
    if len(coords) < 100:
        return None
    x = coords - coords.mean(0)
    w, v = np.linalg.eigh(x.T @ x / len(x))
    if w[0] > flat * w[1]:
        return None
    ax = int(np.argmax(np.abs(v[:, 0])))
    a, b = [i for i in range(3) if i != ax]
    u0, t0 = coords[:, a].min(), coords[:, b].min()
    ui, ti = coords[:, a] - u0, coords[:, b] - t0
    shape2 = (ui.max() + 3, ti.max() + 3)
    ui, ti = ui + 1, ti + 1
    grid = np.zeros(shape2, bool)
    grid[ui, ti] = True
    holes = ndi.binary_fill_holes(grid) & ~grid
    if not holes.any():
        return None
    hl, hn = ndi.label(holes)
    sizes = np.bincount(hl.ravel())
    keep = sizes <= max_hole
    keep[0] = False
    holes = keep[hl]
    if not holes.any():
        return None
    hsum = np.zeros(shape2); hcnt = np.zeros(shape2)
    np.add.at(hsum, (ui, ti), coords[:, ax].astype(float))
    np.add.at(hcnt, (ui, ti), 1)
    ring = ndi.binary_dilation(holes, iterations=4) & grid
    kp = np.argwhere(ring)
    if len(kp) < 3:
        return None
    kh = hsum[ring] / hcnt[ring]
    qp = np.argwhere(holes)
    try:
        qh = griddata(kp, kh, qp, method="linear")
    except Exception:  # degenerate (collinear) ring
        qh = np.full(len(qp), np.nan)
    bad = ~np.isfinite(qh)
    if bad.any():
        qh[bad] = griddata(kp, kh, qp[bad], method="nearest")
    hmap = np.full(shape2, np.nan)
    hmap[grid] = hsum[grid] / hcnt[grid]
    hmap[holes] = 0.0
    hmap[tuple(qp.T)] = qh
    pts = []
    for (p, q), h in zip(qp, qh):
        nb = [h] + [hmap[p + dp, q + dq] for dp, dq in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    if 0 <= p + dp < shape2[0] and 0 <= q + dq < shape2[1] and np.isfinite(hmap[p + dp, q + dq])]
        lo, hi = int(np.floor(min(h, (min(nb) + h) / 2))), int(np.ceil(max(h, (max(nb) + h) / 2)))
        for z in range(lo, hi + 1):
            pt = [0, 0, 0]
            pt[a], pt[b], pt[ax] = p - 1 + u0, q - 1 + t0, z
            pts.append(pt)
    return np.array(pts, dtype=int) if pts else None


def sheet_hole_fill(mask: np.ndarray, prob: np.ndarray | None = None, tile: int = 64, stride: int = 32,
                    max_hole: int = 4096, min_prob: float = 0.0, flat: float = 0.25,
                    return_stats: bool = False):
    """Fill holes in sheet components (dim-1 features) and keep a component's fill only if it lowers that
    component's b1 without touching any other component (no new merges)."""
    out = np.ascontiguousarray(mask, dtype=bool).copy()
    lab, n = cc3d.connected_components(out, connectivity=6, return_N=True)
    stats = {"components": int(n), "with_holes": 0, "accepted": 0, "b1_before": 0, "b1_after": 0, "added": 0}
    if n == 0:
        return (out, stats) if return_stats else out
    for cid, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sl = tuple(slice(max(0, s.start - 1), min(dim, s.stop + 1)) for s, dim in zip(sl, out.shape))
        sub = lab[sl]
        comp = sub == cid
        b1 = _component_b1(comp)
        if b1 <= 0:
            continue
        stats["with_holes"] += 1
        stats["b1_before"] += b1
        coords_all = np.argwhere(comp)
        add = np.zeros_like(comp)
        shp = comp.shape
        starts = [list(range(0, max(1, s - tile // 2), stride)) or [0] for s in shp]
        for z0 in starts[0]:
            for y0 in starts[1]:
                for x0 in starts[2]:
                    lo = np.array([z0, y0, x0]); hi = lo + tile
                    inside = np.all((coords_all >= lo) & (coords_all < hi), axis=1)
                    pts = _tile_fill(coords_all[inside], flat, max_hole)
                    if pts is None:
                        continue
                    ok = np.all((pts >= 0) & (pts < np.array(shp)), axis=1)
                    pts = pts[ok]
                    add[pts[:, 0], pts[:, 1], pts[:, 2]] = True
        add &= ~comp
        if min_prob > 0 and prob is not None:
            add &= prob[sl] >= min_prob
        others = (sub > 0) & (sub != cid)
        if others.any():
            add &= ~ndi.binary_dilation(others, structure=np.ones((3, 3, 3), bool))
        if not add.any():
            stats["b1_after"] += b1
            continue
        cand = comp | add
        # keep only the part of the fill that is face-connected to the component
        cl = cc3d.connected_components(cand, connectivity=6)
        main = cl[tuple(coords_all[0])]
        cand = cl == main
        b1_new = _component_b1(cand)
        if b1_new < b1:
            out[sl] |= cand & ~comp
            stats["accepted"] += 1
            stats["added"] += int((cand & ~comp).sum())
            stats["b1_after"] += b1_new
        else:
            stats["b1_after"] += b1
    return (out, stats) if return_stats else out


_S6 = ndi.generate_binary_structure(3, 1)


def _merge_free(shell: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Drop shell voxels that touch (26-neighbourhood) two different face-connected components."""
    lab = cc3d.connected_components(np.ascontiguousarray(mask, dtype=bool), connectivity=6).astype(np.int64)
    big = lab.max() + 1
    hi = ndi.maximum_filter(lab, size=3)
    lo = ndi.minimum_filter(np.where(lab > 0, lab, big), size=3)
    return shell & ~((hi > 0) & (lo < big) & (hi != lo))


def thicken(mask: np.ndarray, prob: np.ndarray | None = None, p_min: float = 0.0, iterations: int = 1,
            no_merge: bool = False) -> np.ndarray:
    """Grow the sheet by face-adjacent shells, each voxel only if prob >= p_min (p_min=0: plain dilation).

    Thin oblique sheets (<=2 voxels across) touch only along edges/corners in places, which the
    6-connected scorer counts as tunnels; one or two supported shells make them face-connected."""
    out = mask.astype(bool)
    for _ in range(iterations):
        shell = ndi.binary_dilation(out, structure=_S6) & ~out
        if prob is not None and p_min > 0:
            shell &= prob >= p_min
        if no_merge:
            shell = _merge_free(shell, out)
        out = out | shell
    return out


def octant_select(base: np.ndarray, candidates, border: int = 3) -> tuple[np.ndarray, list]:
    """Metric-aware choice between additive repairs, one decision per scorer octant.

    TopoScore counts features separately in the 2x2x2 octants, after setting unlabelled voxels
    (always including a `border`-voxel shell on every face) to background. For each octant, the
    candidate whose Betti counts are all <= the base counts and whose total is smallest replaces
    the base there; otherwise the base is kept. Candidates are meant to be supersets of the base
    (thickening, plugs, hole fills), so seams between octants never remove foreground.
    Returns the mask and the per-octant choice (-1 = base, i = candidate index)."""
    from nnunet_comparison.topo_proxy import betti, octants

    def scored(m):
        if border > 0:
            m = m.copy()
            m[:border], m[-border:] = False, False
            m[:, :border], m[:, -border:] = False, False
            m[:, :, :border], m[:, :, -border:] = False, False
        return m

    base = base.astype(bool)
    sb = scored(base)
    sc = [scored(np.asarray(c, dtype=bool)) for c in candidates]
    out, choice = base.copy(), []
    for s in octants(base.shape):
        best = np.array(betti(sb[s]))
        pick = -1
        for i, c in enumerate(sc):
            b = np.array(betti(c[s]))
            if (b <= best).all() and b.sum() < best.sum():
                best, pick = b, i
        if pick >= 0:
            out[s] = np.asarray(candidates[pick], dtype=bool)[s]
        choice.append(pick)
    return out, choice
