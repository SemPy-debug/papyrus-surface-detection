"""Sheet-wise hole-filled validation labels, closer to the organisers' minimal test-label fix (Kaggle discussion 672996:
regions with anomalous Betti numbers found automatically, small cavities filled, tunnels filled where that does not
disrupt the sheet, as few changed voxels as possible). Made from the original labels only:
  1. sheets = 6-connected components of the surface class (the metric's foreground connectivity);
  2. each sheet alone gets a 3x3x3 binary closing (1 iteration); a closing voxel is kept only if it is not an ignored
     voxel (label 2 stays 2) and has no voxel of another sheet in its 26-neighbourhood, so no two sheets merge;
  3. enclosed cavities of the result (background components that do not reach the volume border, 26-connected as
     in the metric) are filled, except ignored voxels.
tools/make_closed_labels.py applies one global closing instead, which joins neighbouring sheets in 18 of the 22
validation labels. Writes OUT/<id>_lab.tif and OUT/manifest.csv with the same columns (images unchanged).
    python tools/make_minfix_labels.py [--manifest VAL_MANIFEST] [--out WORK_DIR/data/val_minfix]"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

CUBE = np.ones((3, 3, 3), bool)


def minfix(gt: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Return (new label volume, voxels added by the per-sheet closings, voxels added by cavity filling)."""
    import cc3d

    s, ign = gt == 1, gt == 2
    lab = cc3d.connected_components(s, connectivity=6)
    add = np.zeros_like(s)
    for a, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        bb = tuple(slice(max(0, x.start - 2), min(dim, x.stop + 2)) for x, dim in zip(sl, s.shape))
        sheet = lab[bb] == a
        closed = ndi.binary_closing(np.pad(sheet, 2), CUBE, iterations=1)[2:-2, 2:-2, 2:-2]
        new = closed & ~s[bb] & ~ign[bb]
        if not new.any():
            continue
        others = s[bb] & ~sheet
        if others.any():
            new &= ~ndi.binary_dilation(others, CUBE)
        add[bb] |= new
    s2 = s | add
    filled = ndi.binary_fill_holes(s2, structure=CUBE) & ~ign
    out = np.where(ign, 2, filled).astype(gt.dtype)
    return out, int(add.sum()), int((filled & ~s2).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    work = Path(os.environ.get("WORK_DIR") or Path.home() / "vesuvius-work")
    ap.add_argument("--manifest", type=Path,
                    default=Path(os.environ.get("VAL_MANIFEST") or work / "data/val_all/manifest.csv"))
    ap.add_argument("--out", type=Path, default=work / "data/val_minfix")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(args.manifest)))
    out = []
    for r in rows:
        if r["split"] == "val":
            label = Path(r["label"]) if Path(r["label"]).is_absolute() else args.manifest.parent / r["label"]
            gt = tifffile.imread(label)
            new, n_close, n_fill = minfix(gt)
            p = args.out / f"{r['id']}_lab.tif"
            tifffile.imwrite(p, new, compression="zlib")
            n1 = max(int((gt == 1).sum()), 1)
            print(f"{r['id']}: +{n_close} closing voxels ({100 * n_close / n1:.2f}%), +{n_fill} cavity voxels", flush=True)
            image = Path(r["image"]) if Path(r["image"]).is_absolute() else args.manifest.parent / r["image"]
            r = dict(r, image=str(image.resolve()), label=str(p.resolve()))
        out.append(r)
    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
