"""Report-only: are predicted tunnels/components made by the scorer's ignore truncation? Tile-summed Betti counts of the
shipped masks before truncation (raw mask) and after (label 2 -> background), plus component sizes after truncation."""
import csv
from pathlib import Path
import numpy as np, tifffile, cc3d
from concurrent.futures import ProcessPoolExecutor
W = Path.home() / "vesuvius-work"; M = W / "post/try-1205/rg_masks_vm_ens_tta"
def unpack(p):
    z = np.load(p); return np.unpackbits(z["bits"])[: int(np.prod(z["shape"]))].reshape(tuple(z["shape"])).astype(bool)
def job(r):
    from nnunet_comparison.topo_proxy import betti_tiles, octants
    cid = r["id"]; mf = tifffile.imread(W / "data/val_minfix" / f"{cid}_lab.tif")
    m = unpack(M / "shipped" / f"{cid}.npz")
    pre = betti_tiles(m); post = betti_tiles(m, mf)
    t = m & (mf != 2)
    small = tiny = 0
    for s in octants(t.shape):
        lab, n = cc3d.connected_components(t[s], connectivity=6, return_N=True)
        if n:
            sz = np.bincount(lab.ravel())[1:]
            small += int((sz < 1000).sum()); tiny += int((sz < 50).sum())
    return cid, r["scroll_id"], pre.tolist(), post.tolist(), small, tiny, float(m[mf == 2].mean()) if (mf == 2).any() else 0.0, float((mf == 2).mean())
rows = [r for r in csv.DictReader(open(W / "data/val_all/manifest.csv")) if r["split"] == "val"]
with ProcessPoolExecutor(3) as ex:
    res = list(ex.map(job, rows))
print(f"{'id':>11} {'sc':>5} {'pre b0/b1/b2':>14} {'post b0/b1/b2':>14} {'<1000':>6} {'<50':>5} {'pred in ign':>11} {'ign frac':>8}")
for cid, sc, pre, post, small, tiny, fi, fr in res:
    print(f"{cid:>11} {sc:>5} {'/'.join(map(str, pre)):>14} {'/'.join(map(str, post)):>14} {small:>6} {tiny:>5} {fi:>11.3f} {fr:>8.2f}")
pre1 = [x[2][1] for x in res]; post1 = [x[3][1] for x in res]; pre0 = [x[2][0] for x in res]; post0 = [x[3][0] for x in res]
print(f"median b1 pre {np.median(pre1):.0f} post {np.median(post1):.0f}; median b0 pre {np.median(pre0):.0f} post {np.median(post0):.0f}")
