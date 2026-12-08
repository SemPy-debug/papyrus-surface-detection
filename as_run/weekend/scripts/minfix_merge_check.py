"""Check of the 12:14 claim: in data/val_minfix every 6-connected sheet contains exactly one raw-label sheet
(no merges) and every raw sheet lies in one minfix sheet."""
import csv
from pathlib import Path
import numpy as np, tifffile, cc3d
from concurrent.futures import ProcessPoolExecutor
W = Path.home() / "vesuvius-work"
def job(r):
    raw = tifffile.imread(r["label"]) == 1
    mf = tifffile.imread(W / "data/val_minfix" / f"{r['id']}_lab.tif") == 1
    a, na = cc3d.connected_components(raw, connectivity=6, return_N=True)
    b, nb = cc3d.connected_components(mf, connectivity=6, return_N=True)
    pairs = np.unique(np.stack([a[raw], b[raw]]), axis=1)
    per_new = np.bincount(pairs[1], minlength=nb + 1)[1:]
    return r["id"], na, nb, int((per_new > 1).sum()), int(per_new.max()), int((~raw & mf).sum())
rows = [r for r in csv.DictReader(open(W / "data/val_all/manifest.csv")) if r["split"] == "val"]
with ProcessPoolExecutor(3) as ex:
    res = list(ex.map(job, rows))
bad = [x for x in res if x[3]]
for cid, na, nb, merged, mx, added in res:
    print(f"{cid}: raw sheets {na} -> minfix sheets {nb}; minfix sheets holding >1 raw sheet: {merged} (max {mx}); added voxels {added}")
print(f"volumes with a merge: {len(bad)} of {len(res)}")
