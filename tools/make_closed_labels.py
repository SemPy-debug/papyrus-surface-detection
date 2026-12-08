"""Hole-filled validation labels: the hidden test labels were re-issued without the porous holes (Kaggle discussions
671160/672634). This applies the fill participants proposed in 671160, a binary closing with the full 3x3x3 structuring
element, 1 iteration: surface = closing(label == 1) | (label == 1); ignore voxels (label 2) stay ignored. The global
closing can join neighbouring sheets (18 of the 22 validation labels); tools/make_minfix_labels.py closes each sheet on
its own instead, closer to the organisers' minimal fix (discussion 672996).
Writes OUT/<id>_lab.tif and OUT/manifest.csv with the same columns (images unchanged).
    python tools/make_closed_labels.py [--manifest VAL_MANIFEST] [--out WORK_DIR/data/val_closed]"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
work = Path(os.environ.get("WORK_DIR") or Path.home() / "vesuvius-work")
ap.add_argument("--manifest", type=Path, default=Path(os.environ.get("VAL_MANIFEST") or work / "data/val_all/manifest.csv"))
ap.add_argument("--out", type=Path, default=work / "data/val_closed")
args = ap.parse_args()
O = args.out; O.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(args.manifest)))
out = []
for r in rows:
    if r["split"] == "val":
        label = Path(r["label"]) if Path(r["label"]).is_absolute() else args.manifest.parent / r["label"]
        gt = tifffile.imread(label); s = gt == 1
        c = (ndi.binary_closing(s, np.ones((3, 3, 3), bool), iterations=1) | s) & (gt != 2)
        new = np.where(gt == 2, 2, c).astype(gt.dtype)
        p = O / f"{r['id']}_lab.tif"; tifffile.imwrite(p, new, compression="zlib")
        print(f"{r['id']}: +{int(c.sum() - s.sum())} surface voxels ({100 * (c.sum() - s.sum()) / max(s.sum(), 1):.1f}%)", flush=True)
        image = Path(r["image"]) if Path(r["image"]).is_absolute() else args.manifest.parent / r["image"]
        r = dict(r, image=str(image.resolve()), label=str(p.resolve()))
    out.append(r)
with open(O / "manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(out)
