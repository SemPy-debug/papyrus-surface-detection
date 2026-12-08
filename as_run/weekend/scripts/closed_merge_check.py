"""Does the global 3x3x3 closing (data/val_closed) merge different raw-label sheets? Count closed-label sheets that hold
more than one raw 6-connected sheet."""
import csv
from pathlib import Path
import numpy as np, tifffile, cc3d
from concurrent.futures import ProcessPoolExecutor
W = Path.home() / "vesuvius-work"
def job(r):
    raw = tifffile.imread(r["label"]) == 1
    cl = tifffile.imread(W / "data/val_closed" / f"{r['id']}_lab.tif") == 1
    a, na = cc3d.connected_components(raw, connectivity=6, return_N=True)
    b, nb = cc3d.connected_components(cl, connectivity=6, return_N=True)
    pairs = np.unique(np.stack([a[raw], b[raw]]), axis=1)
    per_new = np.bincount(pairs[1], minlength=nb + 1)[1:]
    return r["id"], na, nb, int((per_new > 1).sum()), int(per_new.max())
rows = [r for r in csv.DictReader(open(W / "data/val_all/manifest.csv")) if r["split"] == "val"]
with ProcessPoolExecutor(3) as ex:
    res = list(ex.map(job, rows))
print(f"volumes where the global closing merges raw sheets: {sum(1 for x in res if x[3])} of {len(res)}; "
      f"merged closed sheets in total {sum(x[3] for x in res)}; examples " + ", ".join(f"{x[0]} {x[1]}->{x[2]}" for x in res if x[3])[:300])
