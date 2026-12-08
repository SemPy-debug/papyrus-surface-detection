#!/usr/bin/env python3
"""Hosted Kaggle outputs of several packages on the competition's visible test CT, one row per package: the predicted
surface (yellow) over the axial, coronal and sagittal centre slices, with the mask's foreground fraction. The hidden
test volumes are never visible; this is the visual check of the archive each hosted notebook run wrote.

    python -I tools/kaggle_output_figure.py --ct test_images/1407735.tif \\
        --run "Package 1 (p1all2 v1)=check-p1all2/output/submission.zip" --run "Package 2 (p1f v1)=..." \\
        --out docs/figures/kaggle_visible_test.png

Run with python -I: the archives are downloads.
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402

INK, INK2 = "#191919", "#555555"
YELLOW = np.array((255, 214, 10), np.float32) / 255


def overlay(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, (1, 99))
    g = np.clip((img.astype(np.float32) - lo) / max(float(hi - lo), 1.0), 0, 1)
    rgb = np.repeat(g[..., None], 3, axis=2)
    sel = m > 0
    rgb[sel] = 0.35 * rgb[sel] + 0.65 * YELLOW
    return rgb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ct", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="NAME=SUBMISSION_ZIP")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tile-in", type=float, default=2.0)
    a = ap.parse_args()
    ct = tifffile.imread(a.ct)
    vid = a.ct.stem
    runs = []
    for spec in a.run:
        name, _, zp = spec.partition("=")
        with zipfile.ZipFile(zp) as z:
            member = [n for n in z.namelist() if n.endswith(".tif")]
            assert member == [f"{vid}.tif"], (zp, member)
            m = tifffile.imread(io.BytesIO(z.read(member[0])))
        assert m.shape == ct.shape, (zp, m.shape, ct.shape)
        runs.append((name, m))
    zc, yc, xc = (s // 2 for s in ct.shape)
    cuts = [(f"axial z={zc}", lambda v: v[zc]), (f"coronal y={yc}", lambda v: v[:, yc]),
            (f"sagittal x={xc}", lambda v: v[:, :, xc])]
    t = a.tile_in
    fig_w, fig_h = 0.45 + 3 * t, 0.35 + len(runs) * (t + 0.32)
    fig = plt.figure(figsize=(fig_w, fig_h))
    y = fig_h - 0.35
    for name, m in runs:
        y -= 0.3
        fig.text(0.1 / fig_w, (y + 0.08) / fig_h, f"{name} · foreground {100 * float((m > 0).mean()):.1f} %",
                 fontsize=8.2, color=INK, fontweight="bold")
        y -= t
        for c, (title, cut) in enumerate(cuts):
            ax = fig.add_axes([(0.3 + c * t) / fig_w, y / fig_h, (t - 0.06) / fig_w, (t - 0.06) / fig_h])
            ax.imshow(overlay(cut(ct), cut(m)), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#c2c2c2")
                sp.set_linewidth(0.6)
            ax.text(0.02, 0.98, title, transform=ax.transAxes, fontsize=6.6, color="white", va="top", ha="left",
                    bbox=dict(facecolor="black", alpha=0.45, pad=1.2, linewidth=0))
    fig.text(0.1 / fig_w, (fig_h - 0.22) / fig_h, f"Hosted Kaggle outputs, visible test CT {vid} (prediction in "
             "yellow; no label exists)", fontsize=8.6, color=INK)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
