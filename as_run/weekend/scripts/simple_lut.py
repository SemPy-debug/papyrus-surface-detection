#!/usr/bin/env python3
"""simple_lut.py (5 Dec 2026): lookup table of 3D simple points under BOTH adjacency pairs (6,26) and (26,6).

Neighbourhood code of a voxel: bit j for neighbour position i = (dz+1)*9 + (dy+1)*3 + (dx+1), the centre (i = 13)
skipped, j = i if i < 13 else i - 1. LUT bit [code] = 1 iff a foreground centre with that neighbourhood is simple for
  (6,26):  T6(x, X) == 1 and T26(x, X') == 1      (TopoScore: foreground 6-connected, background 26-connected)
  (26,6):  T26(x, X) == 1 and T6(x, X') == 1      (VOI: 26-connected objects)
with X the foreground and X' the background neighbours, T26(x, Y) = number of 26-components of Y in N26*(x), and
T6(x, Y) = number of 6-components of Y in N18*(x) that contain a 6-neighbour of x (Bertrand and Malandain 1994,
"A new characterization of three-dimensional simple points", geodesic neighbourhoods). Deleting a simple point
preserves the topology of both the foreground and the background.

    ~/vesuvius-work/venv/bin/python simple_lut.py build OUT.npy      # 2^26 entries, bit-packed (little bit order), ~8 MB
    ~/vesuvius-work/venv/bin/python simple_lut.py check OUT.npy      # brute-force Betti comparison on random windows
"""
import hashlib
import sys

import numpy as np

OFFS = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dy, dx) != (0, 0, 0)]


def tables():
    o = np.array(OFFS)
    l1 = np.abs(o).sum(1)
    diff = np.abs(o[:, None, :] - o[None, :, :])
    adj26 = (diff.max(2) == 1)
    adj6 = (diff.sum(2) == 1)
    return adj26, adj6, l1 <= 2, l1 == 1


def build(out):
    import numba

    adj26, adj6, n18, face = tables()
    bits = lambda row: sum(1 << j for j in range(26) if row[j])
    nbr26 = np.array([bits(adj26[j]) for j in range(26)], np.int64)
    nbr6 = np.array([bits(adj6[j]) for j in range(26)], np.int64)
    m18, mface = bits(n18), bits(face)

    @numba.njit(cache=False)
    def ncomp(present, nbr, need_face, mface):
        remaining = present
        n = 0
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

    @numba.njit(parallel=True, cache=False)
    def run(nbr26, nbr6, m18, mface):
        full = (1 << 26) - 1
        lut = np.zeros(1 << 26, np.uint8)
        for code in numba.prange(1 << 26):
            fg = np.int64(code)
            bg = full & ~fg
            if ncomp(fg & m18, nbr6, True, mface) != 1:
                continue
            if ncomp(bg, nbr26, False, mface) != 1:
                continue
            if ncomp(fg, nbr26, False, mface) != 1:
                continue
            if ncomp(bg & m18, nbr6, True, mface) != 1:
                continue
            lut[code] = 1
        return lut

    lut = run(nbr26, nbr6, np.int64(m18), np.int64(mface))
    packed = np.packbits(lut, bitorder="little")
    np.save(out, packed)
    print(f"simple configurations: {int(lut.sum())} of {1 << 26}; wrote {out} sha256 "
          f"{hashlib.sha256(open(out, 'rb').read()).hexdigest()}")


def lookup(packed, codes):
    codes = codes.astype(np.int64)
    return ((packed[codes >> 3] >> (codes & 7)) & 1).astype(bool)


def check(path, n=30000, seed=0):
    sys.path.insert(0, "<project-drive>")
    from nnunet_comparison.topo_proxy import betti
    packed = np.load(path)
    rng = np.random.default_rng(seed)
    bad = {"626": 0, "266": 0}
    tested = 0
    for k in range(n):
        p = (0.25, 0.5, 0.75)[k % 3]
        nb = rng.random(26) < p
        code = int(sum(int(b) << j for j, b in enumerate(nb)))
        w = np.zeros((5, 5, 5), bool)
        for j, (dz, dy, dx) in enumerate(OFFS):
            w[2 + dz, 2 + dy, 2 + dx] = nb[j]
        w[2, 2, 2] = True
        w2 = w.copy()
        w2[2, 2, 2] = False
        same626 = betti(w, essential=False) == betti(w2, essential=False)
        # (26,6) for X is (6,26) for the complement with the centre added (duality of simple points)
        c, c2 = ~w, ~w2
        c[0, :, :] = c[-1, :, :] = c[:, 0, :] = c[:, -1, :] = c[:, :, 0] = c[:, :, -1] = False
        c2[0, :, :] = c2[-1, :, :] = c2[:, 0, :] = c2[:, -1, :] = c2[:, :, 0] = c2[:, :, -1] = False
        same266 = betti(c2, essential=False) == betti(c, essential=False)
        got = bool(lookup(packed, np.array([code]))[0])
        tested += 1
        if got and not same626:
            bad["626"] += 1
        if got and not same266:
            bad["266"] += 1
        if (not got) and same626 and same266:
            bad.setdefault("missed", 0)
            bad["missed"] += 1
    print(f"checked {tested} random neighbourhoods: LUT-simple but topology changed (6,26) {bad['626']}, (26,6) "
          f"{bad['266']}; LUT-nonsimple although both Betti triples equal {bad.get('missed', 0)}")


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]](sys.argv[2])
