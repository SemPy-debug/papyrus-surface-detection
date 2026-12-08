"""Report-only diagnosis: tile-summed Betti counts (topo_proxy, scorer convention) of the shipped masks vs the raw,
closed and minfix labels; label 2 counts as background in both, as in the scorer."""
import csv, sys
from pathlib import Path
import numpy as np, tifffile
from concurrent.futures import ProcessPoolExecutor
W = Path.home() / "vesuvius-work"
M = W / "post/try-1205/rg_masks_vm_ens_tta"
def unpack(p):
    z = np.load(p); return np.unpackbits(z["bits"])[: int(np.prod(z["shape"]))].reshape(tuple(z["shape"])).astype(bool)
def job(r):
    from nnunet_comparison.topo_proxy import betti_tiles
    cid = r["id"]; out = {"id": cid, "scroll": r["scroll_id"]}
    raw = tifffile.imread(r["label"]); mf = tifffile.imread(W / "data/val_minfix" / f"{cid}_lab.tif")
    for arm in sys.argv[1:]:
        m = unpack(M / arm / f"{cid}.npz")
        out[arm] = betti_tiles(m, mf).tolist()
    out["g_minfix"] = betti_tiles(mf == 1, mf).tolist()
    return out
rows = [r for r in csv.DictReader(open(W / "data/val_all/manifest.csv")) if r["split"] == "val"]
with ProcessPoolExecutor(3) as ex:
    res = list(ex.map(job, rows))
arms = sys.argv[1:]
print(f"{'id':>11} {'sc':>5} {'g(minfix)':>12} " + " ".join(f"{a:>16}" for a in arms))
for o in res:
    print(f"{o['id']:>11} {o['scroll']:>5} {'/'.join(map(str, o['g_minfix'])):>12} " + " ".join(f"{'/'.join(map(str, o[a])):>16}" for a in arms))
for a in arms:
    p1 = [o[a][1] for o in res]; p2 = [o[a][2] for o in res]
    print(f"{a}: p1 median {np.median(p1):.0f} (zero in {sum(x == 0 for x in p1)}/22), p2 median {np.median(p2):.0f} (zero in {sum(x == 0 for x in p2)}/22)")
