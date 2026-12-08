"""Report-only: sheet thickness as in the paper (twice the volume over the exposed face area), labels vs shipped masks,
counted on voxels >= 3 voxels from ignored ones (faces belong to the foreground voxel that has them)."""
import csv
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
W = Path.home() / "vesuvius-work"; M = W / "post/try-1205/rg_masks_vm_ens_tta"
def unpack(p):
    z = np.load(p); return np.unpackbits(z["bits"])[: int(np.prod(z["shape"]))].reshape(tuple(z["shape"])).astype(bool)
def tv(m, region):
    faces = np.zeros(m.shape, np.int32)
    for ax in range(3):
        for sh in (1, -1):
            nb = np.roll(m, sh, axis=ax)
            idx = [slice(None)] * 3; idx[ax] = 0 if sh == 1 else -1
            nb[tuple(idx)] = False
            faces += (m & ~nb)
    n = int((m & region).sum()); f = int(faces[region].sum())
    return 2 * n / max(f, 1)
def job(r):
    cid = r["id"]; mf = tifffile.imread(W / "data/val_minfix" / f"{cid}_lab.tif")
    region = ndi.distance_transform_edt(mf != 2) > 3
    raw = tifffile.imread(r["label"])
    return cid, r["scroll_id"], tv(raw == 1, region), tv(mf == 1, region), tv(unpack(M / "shipped" / f"{cid}.npz"), region)
rows = [r for r in csv.DictReader(open(W / "data/val_all/manifest.csv")) if r["split"] == "val"]
with ProcessPoolExecutor(3) as ex:
    res = list(ex.map(job, rows))
for sc in ("53997", "44430"):
    s = [x for x in res if x[1] == sc]
    print(f"scroll {sc} (n={len(s)}): raw label {min(x[2] for x in s):.2f}-{max(x[2] for x in s):.2f} (median {np.median([x[2] for x in s]):.2f}); "
          f"test-like label median {np.median([x[3] for x in s]):.2f}; shipped {min(x[4] for x in s):.2f}-{max(x[4] for x in s):.2f} (median {np.median([x[4] for x in s]):.2f})")
print(f"all 22: raw label median {np.median([x[2] for x in res]):.2f}, shipped median {np.median([x[4] for x in res]):.2f}; shipped thicker in {sum(x[4] > x[2] for x in res)}/22")
