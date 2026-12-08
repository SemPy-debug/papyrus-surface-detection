#!/usr/bin/env python3
"""Error maps of several deployed packages on identical slices of one or more validation volumes (white paper,
Appendix A). Colours and tiles are those of tools/render_review.py: teal correct surface, orange extra
(false positive), yellow missed (false negative), purple unlabelled (not scored), light purple predicted inside the
unlabelled region. The slices are the centre of the scored region (label != 2) per axis, the same for every package.

    python tools/package_compare_figure.py --manifest data/val_closed/manifest.csv --labels hole-filled \\
        --pkg "Package 1=out1/masks:out1/scores_hole-filled.json" --pkg "Package 2=out2/masks:out2/scores_hole-filled.json" \\
        --volume 2770853879 --views axial,coronal --out docs/figures/packages_2770853879.png

--pkg NAME=MASKS[:SCORES]: a folder of <id>.tif masks as deployed and, optionally, the test kit's scores JSON for the
same label version (its per-volume v15 goes into the column title). --in-sample NAME=ID,ID,... marks the columns of
volumes a package was trained on. --title writes one line above the figure.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("render_review", HERE / "render_review.py")
rr = importlib.util.module_from_spec(_spec)
sys.modules["render_review"] = rr          # its dataclasses look their module up by name
_spec.loader.exec_module(rr)
VIEWS = {"axial": 0, "coronal": 1, "sagittal": 2}
INK, INK2 = "#191919", "#555555"


def centre(known: np.ndarray, axis: int) -> int:
    other = tuple(a for a in range(3) if a != axis)
    idx = np.flatnonzero(known.any(axis=other))
    return int((idx[0] + idx[-1]) // 2) if idx.size else known.shape[axis] // 2


def take(vol: np.ndarray, axis: int, i: int) -> np.ndarray:
    return np.take(vol, i, axis=axis)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True, help="CSV with id, image, label (the label version drawn)")
    ap.add_argument("--labels", required=True, choices=("raw", "hole-filled", "sheet-wise"))
    ap.add_argument("--pkg", action="append", required=True, help="NAME=MASKS[:SCORES_JSON]")
    ap.add_argument("--volume", action="append", required=True)
    ap.add_argument("--views", default="axial,coronal")
    ap.add_argument("--in-sample", action="append", default=[], help="NAME=ID,ID,...")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tile-in", type=float, default=1.55)
    a = ap.parse_args()

    rows = {r["id"]: r for r in csv.DictReader(open(a.manifest, newline="", encoding="utf-8"))}
    base = Path(a.manifest).resolve().parent
    pkgs = []
    for spec in a.pkg:
        name, _, rest = spec.partition("=")
        masks, _, scores = rest.partition(":")
        v15 = {}
        if scores:
            d = json.loads(Path(scores).read_text(encoding="utf-8"))
            assert d.get("labels") in (None, a.labels), (scores, d.get("labels"), a.labels)
            v15 = {str(v["id"]): float(v["composite"]) for v in d["per_volume"]}
        pkgs.append((name, Path(masks), v15))
    insample = {}
    for spec in a.in_sample:
        name, _, ids = spec.partition("=")
        insample[name] = set(ids.split(","))
    views = [v.strip() for v in a.views.split(",") if v.strip()]

    def path(p):
        q = Path(p)
        return q if q.is_absolute() else base / q

    n_rows = len(a.volume) * len(views)
    n_cols = 2 + len(pkgs)
    fig_w = a.tile_in * n_cols + 0.75
    head = 0.42 if a.title else 0.12
    fig_h = a.tile_in * n_rows + 0.62 * len(a.volume) + head + 0.62
    fig = plt.figure(figsize=(fig_w, fig_h))
    y = fig_h - head
    if a.title:
        fig.text(0.1 / fig_w, (fig_h - 0.28) / fig_h, a.title, fontsize=9.5, fontweight="bold", color=INK)
    for vid in a.volume:
        r = rows[vid]
        ct = tifffile.imread(path(r["image"]))
        lab = tifffile.imread(path(r["label"]))
        known = lab != 2
        preds = []
        for name, mdir, v15 in pkgs:
            m = tifffile.imread(mdir / f"{vid}.tif") > 0
            assert m.shape == lab.shape, (vid, name, m.shape, lab.shape)
            preds.append(m)
        y -= 0.6
        fig.text(0.1 / fig_w, (y + 0.36) / fig_h, f"volume {vid} · scroll {r.get('scroll_id', '')} · {a.labels} labels",
                 fontsize=8.2, color=INK, fontweight="bold")
        titles = ["CT", "label"]
        for (name, _, v15) in pkgs:
            t = name + (f"\nv15 {v15[vid]:.4f}" if vid in v15 else "")
            if vid in insample.get(name, ()):
                t += " (in-sample)"
            titles.append(t)
        for k, view in enumerate(views):
            ax_i = VIEWS[view]
            i = centre(known, ax_i)
            g = rr.gray(take(ct, ax_i, i))
            l2 = take(lab, ax_i, i)
            tiles = [rr.tile("ct", g, l2, None, None), rr.tile("label", g, l2, None, None)]
            tiles += [rr.tile("error", g, l2, take(p, ax_i, i), None) for p in preds]
            y -= a.tile_in
            for c, im in enumerate(tiles):
                ax = fig.add_axes([(0.55 + c * a.tile_in) / fig_w, y / fig_h, (a.tile_in - 0.06) / fig_w,
                                   (a.tile_in - 0.06) / fig_h])
                ax.imshow(np.clip(im, 0, 1), interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#c2c2c2")
                    sp.set_linewidth(0.6)
                if k == 0:
                    ax.set_title(titles[c] if c >= 2 else titles[c], fontsize=7.4, color=INK, pad=3)
            fig.text(0.42 / fig_w, (y + a.tile_in / 2) / fig_h, f"{view}\n{rr.AXIS_NAME[ax_i]}={i}", rotation=90,
                     fontsize=7, color=INK2, ha="center", va="center")
    handles = [Patch(facecolor=rr._hex(c), edgecolor="#666666", linewidth=0.3, label=txt) for c, txt in rr.LEGEND]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.8, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
