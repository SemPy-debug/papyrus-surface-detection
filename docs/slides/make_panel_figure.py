"""Cut a review panel of tools/render_review.py down to chosen rows and columns, for the slide deck.

    python docs/slides/make_panel_figure.py --panel REVIEW.png --rows 0 1 2 --cols 1 2 3 4 \
        --out docs/slides/img/review_panel.jpg

The tile grid is found from the white gaps between the tiles, so the panel's title strip and row labels are dropped
(the slide labels the columns). Rows and columns count from 0 in the panel's own grid. The training loop's panels are
4 x 5 (rows: axial, coronal, sagittal, maximum projection; columns: CT, label, prediction, error map, predicted
sheets); a comparison panel of tools/render_review.py (<id>_vs_<name>.png) is 6 x 6 (rows: axial, coronal and
sagittal, each at the centre and at the median-error slice; columns: CT, label, error map of the prediction, error
map of the comparison, sheets of each). The output is scaled to --width pixels; .jpg or .png by extension.

Slide 14 uses the panel of validation volume 3978531923 (scroll 53997) that the training loop rendered from the EMA
weights at epoch 2800 (15 majority passes, plug table, dust removal). Slide 16 uses the comparison panel of package 1
against M7 on volume 2770853879, the median volume of scroll 44430 (docs/figures/review-final):
    --panel docs/figures/review-final/hole-filled/2770853879_vs_M7.png --rows 0 2 --cols 1 2 3 \
    --out docs/slides/img/review_panel_final.jpg
Data: Vesuvius Challenge - Surface Detection (Kaggle competition data).
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def tile_runs(nonwhite: np.ndarray, min_len: int = 100) -> list[tuple[int, int]]:
    """Start and end (inclusive) of each run of non-white rows or columns that is long enough to be a tile."""
    runs, start = [], None
    for i, v in enumerate(list(nonwhite) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                runs.append((start, i - 1))
            start = None
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", type=Path, required=True, help="PNG written by tools/render_review.py")
    ap.add_argument("--rows", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--cols", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--gap", type=int, default=6, help="white gap between tiles in the output, before scaling")
    ap.add_argument("--width", type=int, default=1160, help="output width in pixels")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    img = Image.open(a.panel).convert("RGB")
    px = np.asarray(img)
    white = px.min(axis=2) > 245
    cols = tile_runs(white.mean(axis=0) < 0.5)
    rows = tile_runs(white.mean(axis=1) < 0.5)
    if not rows or not cols:
        raise SystemExit(f"no tile grid found in {a.panel}")
    bad = [r for r in a.rows if not 0 <= r < len(rows)] + [c for c in a.cols if not 0 <= c < len(cols)]
    if bad:
        raise SystemExit(f"rows/columns {bad} outside the {len(rows)} x {len(cols)} tile grid of {a.panel}")
    tw = min(c1 - c0 + 1 for c0, c1 in cols)
    th = min(r1 - r0 + 1 for r0, r1 in rows)
    out = Image.new("RGB", (len(a.cols) * tw + (len(a.cols) - 1) * a.gap,
                            len(a.rows) * th + (len(a.rows) - 1) * a.gap), (255, 255, 255))
    for i, r in enumerate(a.rows):
        for j, c in enumerate(a.cols):
            (c0, _), (r0, _) = cols[c], rows[r]
            out.paste(img.crop((c0, r0, c0 + tw, r0 + th)), (j * (tw + a.gap), i * (th + a.gap)))
    height = round(out.height * a.width / out.width)
    out = out.resize((a.width, height), Image.LANCZOS)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.suffix.lower() in (".jpg", ".jpeg"):
        out.save(a.out, quality=90, optimize=True)
    else:
        out.save(a.out, optimize=True)
    print(f"wrote {a.out} ({a.width}x{height}; tiles {th}x{tw}, rows {a.rows}, columns {a.cols})")


if __name__ == "__main__":
    main()
