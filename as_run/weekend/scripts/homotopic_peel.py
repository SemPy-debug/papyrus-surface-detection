"""Homotopic peel of low-probability sheet skin (PostConfig.hpeel_layers; off by default).

Our post-processed sheets are about one voxel thicker than the labels. Where a predicted sheet runs through an ignored
region, the scorer blanks the ignored voxels before it counts components and tunnels, and the thick sheet's skin that
reaches into the labelled band survives as slivers and perforations. The peel removes up to `layers` voxel layers of
skin whose probability is below `tau`, but only voxels that are simple points under both adjacency pairs: (6,26), the
TopoScore convention (foreground 6-connected, background 26-connected), and (26,6), VOI's 26-connected objects. Deleting
a simple point changes neither the components, tunnels and cavities of the mask nor those of its background, so the
peel cannot split or perforate a sheet.

Per layer, the candidates are the mask's boundary voxels (a 6-neighbour in the background) at the start of the layer
with probability below tau, away from the volume border and from the scorer's 2x2x2 octant cuts, so every octant keeps
its own topology. They are processed in the 8 parity subfields: two voxels of one subfield are never 26-adjacent, so the
simultaneous removal of the simple ones equals a sequential removal. Simplicity is read from a precomputed table of all
2^26 neighbourhoods (simple_lut_626_266.npy, bit-packed, SHA-256 checked; build_lut() regenerates it with numba) based
on the topological numbers of Bertrand and Malandain (1994). Deterministic and label-free.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

LUT_FILE = Path(__file__).resolve().with_name("simple_lut_626_266.npy")
LUT_SHA256 = "842c2667a236236082a53959ff48f43f215166ace15a0eefd3a55dcc12184ec9"
OFFSETS = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dy, dx) != (0, 0, 0)]
_CACHE: list = []


def simple_lut() -> np.ndarray:
    """Bit-packed (little bit order) table: bit `code` is set if a foreground voxel whose 26 neighbours are given by
    `code` (bit j = neighbour j in OFFSETS order) is simple under both (6,26) and (26,6)."""
    if not _CACHE:
        data = LUT_FILE.read_bytes()
        if hashlib.sha256(data).hexdigest() != LUT_SHA256:
            raise ValueError(f"{LUT_FILE} differs from the verified table")
        _CACHE.append(np.load(LUT_FILE))
    return _CACHE[0]


def hpeel(mask: np.ndarray, prob: np.ndarray, tau: float, layers: int) -> tuple[np.ndarray, int]:
    """Return (peeled mask, number of removed voxels)."""
    m = np.asarray(mask).astype(bool).copy()
    if layers <= 0 or m.ndim != 3 or min(m.shape) < 3 or not m.any():
        return m, 0
    lut = simple_lut()
    allowed = np.zeros(m.shape, bool)
    allowed[1:-1, 1:-1, 1:-1] = True
    for ax, n in enumerate(m.shape):          # the scorer cuts each axis at n // 2 + n % 2
        c = n // 2 + n % 2
        sl = [slice(None)] * 3
        sl[ax] = slice(max(c - 1, 0), c + 1)
        allowed[tuple(sl)] = False
    low = np.asarray(prob) < tau
    st6 = ndi.generate_binary_structure(3, 1)
    removed = 0
    for _ in range(int(layers)):
        border = m & ~ndi.binary_erosion(m, structure=st6, border_value=1)
        z, y, x = np.nonzero(border & low & allowed)
        if z.size == 0:
            break
        parity = (z & 1) * 4 + (y & 1) * 2 + (x & 1)
        for s in range(8):
            sel = parity == s
            if not sel.any():
                continue
            zs, ys, xs = z[sel], y[sel], x[sel]
            code = np.zeros(zs.size, np.int64)
            for j, (dz, dy, dx) in enumerate(OFFSETS):
                code |= m[zs + dz, ys + dy, xs + dx].astype(np.int64) << j
            ok = ((lut[code >> 3] >> (code & 7)) & 1).astype(bool)
            m[zs[ok], ys[ok], xs[ok]] = False
            removed += int(ok.sum())
    return m, removed


def build_lut(out: Path = LUT_FILE) -> str:
    """Regenerate the table (needs numba; a few seconds on 8 threads). Returns its SHA-256."""
    import numba

    o = np.array(OFFSETS)
    diff = np.abs(o[:, None, :] - o[None, :, :])
    bits = lambda row: sum(1 << j for j in range(26) if row[j])
    nbr26 = np.array([bits(r) for r in diff.max(2) == 1], np.int64)
    nbr6 = np.array([bits(r) for r in diff.sum(2) == 1], np.int64)
    m18, mface = np.int64(bits(np.abs(o).sum(1) <= 2)), np.int64(bits(np.abs(o).sum(1) == 1))

    @numba.njit
    def ncomp(present, nbr, need_face, mface):
        remaining, n = present, 0
        while remaining:
            comp = remaining & (-remaining)
            frontier = comp
            while frontier:
                new = 0
                for j in range(26):
                    if (frontier >> j) & 1:
                        new |= nbr[j]
                new &= present & ~comp
                comp |= new
                frontier = new
            if (not need_face) or (comp & mface):
                n += 1
            remaining &= ~comp
        return n

    @numba.njit(parallel=True)
    def run(nbr26, nbr6, m18, mface):
        full = (1 << 26) - 1
        lut = np.zeros(1 << 26, np.uint8)
        for code in numba.prange(1 << 26):
            fg = np.int64(code)
            bg = full & ~fg
            if (ncomp(fg & m18, nbr6, True, mface) == 1 and ncomp(bg, nbr26, False, mface) == 1
                    and ncomp(fg, nbr26, False, mface) == 1 and ncomp(bg & m18, nbr6, True, mface) == 1):
                lut[code] = 1
        return lut

    np.save(out, np.packbits(run(nbr26, nbr6, m18, mface), bitorder="little"))
    return hashlib.sha256(Path(out).read_bytes()).hexdigest()
