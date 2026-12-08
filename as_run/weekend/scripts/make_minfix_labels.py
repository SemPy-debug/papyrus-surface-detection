"""make_minfix_labels.py (5 Dec 2026): test-like validation labels after the host's description of the hidden-test fix
(discussion 672996: anomalous-Betti regions, small cavities filled, tunnels filled when not disrupting, minimal voxel
change). Made from the raw labels only:
  1. sheets = 6-connected components of the surface class (the metric's foreground connectivity);
  2. each sheet alone gets a 3x3x3 binary closing (1 iteration); a closing voxel is kept only if it is not an ignored
     voxel (label 2 stays 2) and has no voxel of another sheet in its 26-neighbourhood (no merges);
  3. enclosed cavities of the result (26-connected background components not touching the volume border, the metric's
     background connectivity) are filled, except ignored voxels.
Writes data/val_minfix/<id>_lab.tif and a manifest with the val_all columns; prints per-volume voxel changes and the
tile-summed Betti numbers (topo_proxy) of the raw, closed and new labels.

    PYTHONPATH=<project-drive> ~/vesuvius-work/venv/bin/python make_minfix_labels.py [--workers 6]
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cc3d
import numpy as np
import tifffile
from scipy import ndimage as ndi

W = Path.home() / "vesuvius-work"
O = W / "data/val_minfix"
CUBE = np.ones((3, 3, 3), bool)


def minfix(gt):
    s, ign = gt == 1, gt == 2
    lab, n = cc3d.connected_components(s, connectivity=6, return_N=True)
    add = np.zeros_like(s)
    for a, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        bb = tuple(slice(max(0, x.start - 2), min(dim, x.stop + 2)) for x, dim in zip(sl, s.shape))
        A = lab[bb] == a
        closed = ndi.binary_closing(np.pad(A, 2), CUBE, iterations=1)[2:-2, 2:-2, 2:-2]
        new = closed & ~s[bb] & ~ign[bb]
        if not new.any():
            continue
        others = s[bb] & ~A
        if others.any():
            new &= ~ndi.binary_dilation(others, CUBE)
        add[bb] |= new
    s2 = s | add
    filled = ndi.binary_fill_holes(s2, structure=CUBE) & ~ign
    out = np.where(ign, 2, filled).astype(gt.dtype)
    return out, int(add.sum()), int((filled & ~s2).sum())


def job(r):
    from nnunet_comparison.topo_proxy import betti_tiles
    gt = tifffile.imread(r["label"])
    out, n_close, n_fill = minfix(gt)
    p = O / f"{r['id']}_lab.tif"
    tifffile.imwrite(p, out, compression="zlib")
    closed = tifffile.imread(W / "data/val_closed" / f"{r['id']}_lab.tif")
    b = {k: betti_tiles(v == 1, v) for k, v in (("raw", gt), ("closed", closed), ("minfix", out))}
    n1 = int((gt == 1).sum())
    return r["id"], r["scroll_id"], n1, n_close, n_fill, int((closed == 1).sum()) - n1, b, str(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    O.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(W / "data/val_all/manifest.csv")))
    val = [r for r in rows if r["split"] == "val"]
    paths = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for cid, sc, n1, nc, nf, ncl, b, p in ex.map(job, val):
            paths[cid] = p
            f = lambda t: "/".join(str(int(x)) for x in t)
            print(f"{cid:>11} {sc}: +{nc} closing (+{100 * nc / max(n1, 1):.2f}%), +{nf} cavity; global closing "
                  f"+{ncl} (+{100 * ncl / max(n1, 1):.2f}%) | b0/b1/b2 raw {f(b['raw'])} closed {f(b['closed'])} "
                  f"minfix {f(b['minfix'])}", flush=True)
    out = [dict(r, label=paths[r["id"]]) if r["id"] in paths else r for r in rows]
    with open(O / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {len(paths)} labels and {O / 'manifest.csv'}")


if __name__ == "__main__":
    main()
