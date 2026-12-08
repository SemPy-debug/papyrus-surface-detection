"""Test-like validation labels: the hidden test labels were re-issued without the porous holes (Kaggle discussion
671160/672634); the organizers' published fill is a binary closing with the full 3x3x3 structuring element, 1 iteration
(quoted in 671160). Here: surface = closing(label == 1) | (label == 1); ignore voxels (label 2) stay ignored.
Writes data/val_closed/<id>_lab.tif and a manifest with the same columns (images unchanged)."""
import csv
from pathlib import Path
import numpy as np, tifffile
from scipy import ndimage as ndi
W = Path.home() / "vesuvius-work"; O = W / "data/val_closed"
rows = list(csv.DictReader(open(W / "data/val_all/manifest.csv")))
out = []
for r in rows:
    if r["split"] == "val":
        gt = tifffile.imread(r["label"]); s = gt == 1
        c = (ndi.binary_closing(s, np.ones((3, 3, 3), bool), iterations=1) | s) & (gt != 2)
        new = np.where(gt == 2, 2, c).astype(gt.dtype)
        p = O / f"{r['id']}_lab.tif"; tifffile.imwrite(p, new, compression="zlib")
        print(f"{r['id']}: +{int(c.sum() - s.sum())} surface voxels ({100 * (c.sum() - s.sum()) / max(s.sum(), 1):.1f}%)", flush=True)
        r = dict(r, label=str(p))
    out.append(r)
with open(O / "manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(out)
