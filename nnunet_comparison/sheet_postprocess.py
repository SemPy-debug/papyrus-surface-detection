"""Toggleable, metric-oriented postprocessing for papyrus-sheet probabilities.

Combines the steps that separate top Vesuvius surface-detection teams, each switchable
so it can be kept only if it raises the official v15 score on grouped validation:

1. hysteresis       seeds >= t_high grown through >= t_low (26-connected)       (12th/8th)
2. dust             drop 26-connected components smaller than ``min_size``      (1st/4th)
3. plane_fill       per component and tile: PCA plane, 2-D hole fill, height
                    interpolation back to 3-D (1st height-map + 4th PCA fill)
4. fill3d           scipy binary_fill_holes on the 3-D mask                      (1st)
5. plug6            add one voxel wherever two foreground voxels touch only by an
                    edge/corner, so 26-connected sheets are also 6-connected
                    (the v15 topology term uses 6-connectivity; cf. 1st 2x2x2 LUT)

Only numpy/scipy are needed, so the same code runs on Kaggle offline.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import griddata

S26 = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class PostConfig:
    t_high: float = 0.5
    t_low: float = 0.5
    min_size: int = 20000
    plane_fill: bool = False
    plane_tile: int = 64
    plane_max_hole: int = 400       # max 2-D hole area (pixels) to fill
    plane_min_prob: float = 0.0     # only fill voxels whose probability >= this
    fill3d: bool = False
    plug6: bool = False
    dust_conn: int = 26             # 6: face-connected component sizes
    median_iter: int = 0            # iterations of the 3x3x3 binary majority filter (10th/13th/18th place)
    median_k: int = 14              # keep a voxel if >= median_k of its 27-window are set (14 = median)
    lut_plug: bool = False          # 1st-place 2x2x2 plug table applied to convergence (after plug6, if both)
    dust_after: int = 0             # > 0: remove 26-connected components below this size at the very end
    close_r: float = 0.0            # > 0: per-sheet closing with a ball of this radius (1st place: 3.25)
    close_guard: bool = False       # close only sheets with tunnels, and keep a closing only if it removes some
    thicken_p: float = -1.0         # >= 0: grow face-adjacent shells where prob >= thicken_p (topology repair)
    thicken_iter: int = 1
    thicken_no_merge: bool = True   # never let a shell voxel join two different components
    split_core: float = 0.0         # > 0: bridge cut. Split a component that joins several high-probability cores
                                    # (prob >= split_core, >= split_min voxels each) along watershed lines of the
                                    # probability, leaving no 26-contact between the parts (split_cores)
    split_min: int = 2000
    topo_levels: tuple = ()         # extra majority-pass counts; per scorer octant, the heavier result replaces the
                                    # base only where no Betti count rises and the total falls (topo_repair.octant_select)

    def to_json(self) -> str:
        d = asdict(self)
        if d["thicken_p"] < 0:  # keep cache keys of configs that predate the thickening option
            for k in ("thicken_p", "thicken_iter", "thicken_no_merge"):
                d.pop(k)
        d["topo_levels"] = list(d["topo_levels"])
        for k, default in (("dust_conn", 26), ("median_iter", 0), ("median_k", 14), ("lut_plug", False),
                           ("dust_after", 0), ("close_r", 0.0),
                           ("close_guard", False), ("topo_levels", []), ("split_core", 0.0), ("split_min", 2000)):  # likewise for later options
            if d[k] == default:
                d.pop(k)
        return json.dumps(d, sort_keys=True)

    @classmethod
    def from_dict(cls, d):
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "topo_levels" in d:
            d["topo_levels"] = tuple(int(x) for x in d["topo_levels"])
        return cls(**d)


def hysteresis(prob: np.ndarray, t_high: float, t_low: float) -> np.ndarray:
    high = prob >= t_high
    if t_low >= t_high:
        return high
    low = prob >= t_low
    lab, n = ndi.label(low, structure=S26)
    if n == 0:
        return low
    keep = np.zeros(n + 1, dtype=bool)
    keep[np.unique(lab[high])] = True
    keep[0] = False
    return keep[lab]


def dust(mask: np.ndarray, min_size: int, connectivity: int = 26) -> np.ndarray:
    """Drop connected components smaller than min_size voxels. connectivity=6 counts face-connected
    pieces as the metric's foreground does (1st/9th place found this better than 26)."""
    if min_size <= 1 or not mask.any():
        return mask
    lab, n = ndi.label(mask, structure=S26 if connectivity == 26 else ndi.generate_binary_structure(3, 1))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= min_size
    keep[0] = False
    return keep[lab]


def _fill_component_tile(coords: np.ndarray, shape, prob, cfg: PostConfig):
    """coords: (N,3) voxel coordinates of one component inside one tile."""
    if len(coords) < 50:
        return None
    centre = coords.mean(0)
    x = coords - centre
    w, v = np.linalg.eigh(x.T @ x / len(x))
    normal = v[:, 0]
    if w[0] > 0.15 * w[1]:          # not sheet-like at this scale
        return None
    # Height map along the volume axis closest to the normal: exact integer grid, no aliasing.
    ax = int(np.argmax(np.abs(normal)))
    a, b = [i for i in range(3) if i != ax]
    u0, t0 = coords[:, a].min(), coords[:, b].min()
    ui = coords[:, a] - u0
    ti = coords[:, b] - t0
    h = coords[:, ax].astype(np.float64)
    grid = np.zeros((ui.max() + 1, ti.max() + 1), dtype=bool)
    grid[ui, ti] = True
    filled = ndi.binary_fill_holes(grid)
    holes = filled & ~grid
    if not holes.any():
        return None
    hl, hn = ndi.label(holes)
    sizes = np.bincount(hl.ravel())
    small = sizes <= cfg.plane_max_hole
    small[0] = False
    holes = small[hl]
    if not holes.any():
        return None
    # height map on occupied pixels (mean height per pixel), linear interpolation into holes
    hsum = np.zeros(grid.shape)
    hcnt = np.zeros(grid.shape)
    np.add.at(hsum, (ui, ti), h)
    np.add.at(hcnt, (ui, ti), 1)
    known = hcnt > 0
    kp = np.argwhere(known)
    kh = hsum[known] / hcnt[known]
    qp = np.argwhere(holes)
    qh = griddata(kp, kh, qp, method="linear")
    bad = ~np.isfinite(qh)
    if bad.any():
        qh[bad] = griddata(kp, kh, qp[bad], method="nearest")
    pts = np.zeros((len(qp), 3), dtype=int)
    pts[:, a] = qp[:, 0] + u0
    pts[:, b] = qp[:, 1] + t0
    pts[:, ax] = np.round(qh).astype(int)
    ok = np.all((pts >= 0) & (pts < np.array(shape)), axis=1)
    pts = pts[ok]
    if cfg.plane_min_prob > 0 and len(pts):
        pts = pts[prob[pts[:, 0], pts[:, 1], pts[:, 2]] >= cfg.plane_min_prob]
    return pts


def plane_fill(mask: np.ndarray, prob: np.ndarray, cfg: PostConfig) -> np.ndarray:
    out = mask.copy()
    lab, n = ndi.label(mask, structure=S26)
    if n == 0:
        return out
    T = cfg.plane_tile
    shape = mask.shape
    starts = [range(0, s, T) for s in shape]
    for z0, y0, x0 in itertools.product(*starts):
        sl = (slice(z0, z0 + T), slice(y0, y0 + T), slice(x0, x0 + T))
        tile = lab[sl]
        ids = np.unique(tile)
        for cid in ids[ids > 0]:
            c = np.argwhere(tile == cid) + np.array([z0, y0, x0])
            pts = _fill_component_tile(c, shape, prob, cfg)
            if pts is not None and len(pts):
                out[pts[:, 0], pts[:, 1], pts[:, 2]] = True
    return out


def plug6(mask: np.ndarray, prob: np.ndarray | None = None) -> np.ndarray:
    """Make edge/corner-only contacts face-connected by adding one bridging voxel."""
    m = mask.copy()
    p = prob if prob is not None else np.zeros(mask.shape, dtype=np.float32)
    D = m.shape

    def sh(a, d):
        # value of a at (x + d), zero outside
        out = np.zeros_like(a)
        src = tuple(slice(max(0, k), D[i] + min(0, k)) for i, k in enumerate(d))
        dst = tuple(slice(max(0, -k), D[i] + min(0, -k)) for i, k in enumerate(d))
        out[dst] = a[src]
        return out

    for _ in range(2):  # a second pass resolves body diagonals created by the first
        changed = False
        for d in itertools.product((-1, 0, 1), repeat=3):
            nz = sum(1 for k in d if k)
            if nz < 2 or d < (0, 0, 0):
                continue
            nb = sh(m, d)
            pair = m & nb
            if not pair.any():
                continue
            # face-adjacent intermediates along the path from x to x+d
            inter = []
            for axes in itertools.permutations([i for i in range(3) if d[i]]):
                step = [0, 0, 0]
                path_ok = None
                for ax in axes[:-1]:
                    step[ax] = d[ax]
                    s = tuple(step)
                    path_ok = sh(m, s) if path_ok is None else path_ok & sh(m, s)
                inter.append((tuple(step) if nz == 2 else None, path_ok))
            connected = np.zeros_like(m)
            for _, ok in inter:
                connected |= ok
            need = pair & ~connected
            if not need.any():
                continue
            # add the first intermediate voxel (choose the more probable of the axis steps)
            idx = np.argwhere(need)
            cands = []
            for ax in [i for i in range(3) if d[i]]:
                step = np.zeros(3, dtype=int)
                step[ax] = d[ax]
                cands.append(step)
            cands = np.array(cands)
            pts = idx[:, None, :] + cands[None]                     # (N, k, 3)
            pts = np.clip(pts, 0, np.array(D) - 1)
            scores = p[pts[..., 0], pts[..., 1], pts[..., 2]]
            best = pts[np.arange(len(idx)), scores.argmax(1)]
            m[best[:, 0], best[:, 1], best[:, 2]] = True
            changed = True
        if not changed:
            break
    return m


def majority3(mask: np.ndarray, k: int = 14) -> np.ndarray:
    """One pass of a 3x3x3 binary rank filter: keep a voxel iff >= k of its 27-window are set.
    k = 14 is the median filter (identical to ndi.median_filter(mask, size=3) with its reflect boundary);
    smaller k closes more, larger k opens more."""
    return ndi.uniform_filter(mask.astype(np.float32), size=3, mode="reflect") > (k - 0.5) / 27


def close_sheets(mask: np.ndarray, radius: float = 3.25, guard: bool = False) -> np.ndarray:
    """Close each 26-connected sheet on its own and add only voxels that keep it apart from every other sheet.

    Follows the 1st-place step: closing (dilation then erosion with a ball, zero border) unioned with the sheet,
    applied per sheet so the gap between two neighbouring sheets is never filled. Added voxels that would touch
    another sheet, including voxels already added to it, are dropped, so no two sheets merge. Larger sheets go
    first. The ball is applied through exact Euclidean distance transforms on the padded bounding box.

    With guard=True a sheet is closed only if it has tunnels (b1 > 0 with 6-connected foreground and 26-connected
    background, as the metric counts them), and the closing is kept only if it lowers that count, in the spirit of
    the 1st place's Euler check."""
    import cc3d
    m = np.ascontiguousarray(mask, dtype=bool)
    lab = cc3d.connected_components(m, connectivity=26).astype(np.int32)
    if lab.max() == 0:
        return m.copy()
    sizes = np.bincount(lab.ravel())
    pad = int(np.ceil(radius)) + 1
    objs = ndi.find_objects(lab)
    for i in sorted(range(1, len(sizes)), key=lambda i: -sizes[i]):
        sl = objs[i - 1]
        if sl is None:
            continue
        box = tuple(slice(max(a.start - pad, 0), min(a.stop + pad, n)) for a, n in zip(sl, m.shape))
        sub = lab[box]
        comp = np.pad(sub == i, pad)                    # zero border, like binary_closing's border_value=0
        if guard:
            from nnunet_comparison.topo_proxy import betti
            b1 = betti(comp)[1]
            if b1 == 0:
                continue
        dil = ndi.distance_transform_edt(~comp) <= radius
        closed = ndi.distance_transform_edt(dil) > radius
        add = (closed & ~comp)[pad:-pad, pad:-pad, pad:-pad] & (sub == 0)
        if not add.any():
            continue
        if guard:
            trial = comp.copy()
            trial[pad:-pad, pad:-pad, pad:-pad] |= add
            if betti(trial)[1] >= b1:
                continue
        other = (sub > 0) & (sub != i)
        add &= ~ndi.binary_dilation(other, S26)
        sub[add] = i                                     # later sheets see these voxels as occupied
    return lab > 0


def split_cores(m: np.ndarray, prob: np.ndarray, t_seed: float, min_seed: int) -> np.ndarray:
    """Bridge cut for merged sheets. Seeds are 26-connected cores of the mask with prob >= t_seed and at least
    min_seed voxels. In every 26-component of the mask that holds two or more seeds, each voxel is assigned to a
    seed by a watershed on -prob (bridges between sheets are low-probability), and a voxel is removed wherever a
    26-neighbour carries a higher seed label, so no 26-contact remains between the parts (and later 2x2x2 plugs
    cannot rejoin them). Components with fewer than two seeds are unchanged. Risk: one sheet whose core breaks
    into two large seeds is split as well; the official score decides whether to use it."""
    from skimage.segmentation import watershed
    m = np.asarray(m).astype(bool)
    seeds, ns = ndi.label(m & (prob >= t_seed), structure=S26)
    if ns < 2:
        return m
    big = np.bincount(seeds.ravel()) >= min_seed
    big[0] = False
    seeds = np.where(big[seeds], seeds, 0)
    comp, _ = ndi.label(m, structure=S26)
    pairs = np.unique(np.stack([comp[seeds > 0], seeds[seeds > 0]]), axis=1)
    cid, nseed = np.unique(pairs[0], return_counts=True)
    multi = cid[nseed >= 2]
    if multi.size == 0:
        return m
    region = np.isin(comp, multi)
    zz, yy, xx = np.nonzero(region)
    box = tuple(slice(int(a.min()), int(a.max()) + 1) for a in (zz, yy, xx))
    r, sd, pr = region[box], np.where(region[box], seeds[box], 0), prob[box]
    lab = watershed(-pr, markers=sd, mask=r, connectivity=3)
    cut = r & (ndi.maximum_filter(lab, size=3) > lab)
    out = m.copy()
    out[box] &= ~cut
    return out


def postprocess(prob: np.ndarray, cfg: PostConfig) -> np.ndarray:
    prob = np.asarray(prob, dtype=np.float32)
    m = hysteresis(prob, cfg.t_high, cfg.t_low)
    m = dust(m, cfg.min_size, cfg.dust_conn)
    levels = sorted({int(n) for n in cfg.topo_levels if int(n) > cfg.median_iter})
    if not levels:
        for _ in range(cfg.median_iter):
            m = majority3(m, cfg.median_k)
        return _tail(m, prob, cfg)
    # Topology-guided smoothing: one majority sequence, snapshots at the base and every extra level, the same
    # tail on each, then a per-octant choice that never raises a Betti count (see topo_repair.octant_select).
    from nnunet_comparison.topo_repair import octant_select
    snaps, done = {}, 0
    for n in [cfg.median_iter] + levels:
        for _ in range(n - done):
            m = majority3(m, cfg.median_k)
        done = n
        snaps[n] = _tail(m.copy(), prob, cfg).astype(bool)
    out, _ = octant_select(snaps[cfg.median_iter], [snaps[n] for n in levels])
    return out.astype(np.uint8)


def _tail(m: np.ndarray, prob: np.ndarray, cfg: PostConfig) -> np.ndarray:
    """Everything after the majority filter."""
    if cfg.split_core > 0:
        m = split_cores(m, prob, cfg.split_core, cfg.split_min)
    if cfg.close_r > 0:
        m = close_sheets(m, cfg.close_r, cfg.close_guard)
    if cfg.plane_fill:
        m = plane_fill(m, prob, cfg)
    if cfg.fill3d:
        m = ndi.binary_fill_holes(m)
    if cfg.thicken_p >= 0:
        from nnunet_comparison.topo_repair import thicken
        m = thicken(m, prob, p_min=cfg.thicken_p, iterations=cfg.thicken_iter, no_merge=cfg.thicken_no_merge)
    if cfg.plug6:
        m = plug6(m, prob)
    if cfg.lut_plug:
        from nnunet_comparison.plug_lut import lut_plug
        m = lut_plug(m)
    if cfg.dust_after > 0:
        m = dust(m, cfg.dust_after)
    return m.astype(np.uint8)
