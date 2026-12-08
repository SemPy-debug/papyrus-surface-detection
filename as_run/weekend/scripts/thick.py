"""Report-only: sheet thickness of the labels vs the shipped masks, away from ignored voxels (>= 3 voxels from label 2):
thickness ~ 2 x mean EDT at the medial voxels (local maxima of the inside distance)."""
import csv
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
W = Path.home() / "vesuvius-work"; M = W / "post/try-1205/rg_masks_vm_ens_tta"
def unpack(p):
    z = np.load(p); return np.unpackbits(z["bits"])[: int(np.prod(z["shape"]))].reshape(tuple(z["shape"])).astype(bool)
def thick(m, region):
    d = ndi.distance_transform_edt(m)
    mx = ndi.maximum_filter(d, size=3)
    med = m & (d >= mx) & region
    return 2 * float(d[med].mean()) if med.any() else float("nan"), int((m & region).sum())
def job(r):
    cid = r["id"]; mf = tifffile.imread(W / "data/val_minfix" / f"{cid}_lab.tif")
    far = ndi.distance_transform_edt(mf != 2) > 3
    m = unpack(M / "shipped" / f"{cid}.npz")
    tg, ng = thick(mf == 1, far); tp, npred = thick(m, far)
    return cid, r["scroll_id"], tg, tp, ng, npred
rows = [r for r in csv.DictReader(open(W / "data/val_all/manifest.csv")) if r["split"] == "val"]
with ProcessPoolExecutor(3) as ex:
    res = list(ex.map(job, rows))
for cid, sc, tg, tp, ng, npred in res:
    print(f"{cid:>11} {sc}: label thickness {tg:.2f}, shipped {tp:.2f}; voxels label {ng} shipped {npred} (ratio {npred / max(ng, 1):.2f})")
print(f"median thickness label {np.median([x[2] for x in res]):.2f} shipped {np.median([x[3] for x in res]):.2f}")
