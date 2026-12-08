#!/usr/bin/env python3
"""Error maps of one deployed package on every validation volume, one tile per volume (white paper, Appendix A).
Each tile is the centre slice of the scored region (label != 2) along one axis, with the colours of
tools/render_review.py: teal correct surface, orange extra (false positive), yellow missed (false negative), purple
unlabelled (not scored). The tile title gives the volume, its official v15 and, where the package was trained on that
volume, an IN-SAMPLE mark. Volumes are grouped by scroll in manifest order and sorted by v15 within each scroll.

    python tools/error_grid_figure.py --manifest data/val_closed/manifest.csv --labels hole-filled \\
        --masks out_p4/masks --scores out_p4/scores_hole-filled.json --title "Package 4" \\
        --out docs/figures/outputs/grid_p4_hole-filled.png [--in-sample 53997,44430] [--view axial]

--scores: the test kit's scores JSON (per_volume[].composite) or a CSV with columns id and composite.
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
INK, INK2, RED = "#191919", "#555555", "#c62828"


def load_scores(path: str) -> dict[str, float]:
    p = Path(path)
    if p.suffix == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        return {str(v["id"]): float(v["composite"]) for v in d["per_volume"]}
    with p.open(newline="", encoding="utf-8") as fh:
        return {r["id"]: float(r["composite"]) for r in csv.DictReader(fh)}


def centre(known: np.ndarray, axis: int) -> int:
    other = tuple(a for a in range(3) if a != axis)
    idx = np.flatnonzero(known.any(axis=other))
    return int((idx[0] + idx[-1]) // 2) if idx.size else known.shape[axis] // 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True, help="CSV with id, scroll_id, image, label (the label version drawn)")
    ap.add_argument("--labels", required=True, help="label version drawn, for the title")
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--in-sample", default="", help="scroll ids whose volumes the package was trained on")
    ap.add_argument("--view", default="axial", choices=tuple(VIEWS))
    ap.add_argument("--cols", type=int, default=7)
    ap.add_argument("--tile-in", type=float, default=0.98)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.manifest, newline="", encoding="utf-8")))
    base = Path(a.manifest).resolve().parent
    v15 = load_scores(a.scores)
    ins = {s for s in a.in_sample.split(",") if s}
    scrolls = list(dict.fromkeys(r["scroll_id"] for r in rows))
    order = []
    for s in scrolls:
        order += sorted((r for r in rows if r["scroll_id"] == s), key=lambda r: -v15[r["id"]])
    ax_i = VIEWS[a.view]

    def path(p):
        q = Path(p)
        return q if q.is_absolute() else base / q

    t, cols = a.tile_in, a.cols
    n_rows = sum(-(-sum(r["scroll_id"] == s for r in rows) // cols) for s in scrolls)
    head, scroll_head, legend = 0.4, 0.27, 0.42
    fig_w = cols * t + 0.2
    fig_h = head + len(scrolls) * scroll_head + n_rows * (t + 0.2) + legend
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.text(0.1 / fig_w, (fig_h - 0.26) / fig_h, f"{a.title} · {a.labels} labels · centre {a.view} slice of the "
             "scored region", fontsize=8.6, fontweight="bold", color=INK)
    y = fig_h - head
    for s in scrolls:
        sel = [r for r in order if r["scroll_id"] == s]
        mean = sum(v15[r["id"]] for r in sel) / len(sel)
        note = " · IN-SAMPLE (trained on these volumes)" if s in ins else " · out of sample"
        y -= scroll_head
        fig.text(0.1 / fig_w, (y + 0.08) / fig_h, f"scroll {s} · {len(sel)} volumes · mean v15 {mean:.4f}{note}",
                 fontsize=7.6, color=RED if s in ins else INK, fontweight="bold")
        for k, r in enumerate(sel):
            if k % cols == 0:
                y -= t + 0.2
            c = k % cols
            ct = tifffile.imread(path(r["image"]))
            lab = tifffile.imread(path(r["label"]))
            m = tifffile.imread(a.masks / f"{r['id']}.tif") > 0
            assert m.shape == lab.shape == ct.shape, (r["id"], m.shape, lab.shape, ct.shape)
            i = centre(lab != 2, ax_i)
            g = rr.gray(np.take(ct, i, axis=ax_i))
            im = rr.tile("error", g, np.take(lab, i, axis=ax_i), np.take(m, i, axis=ax_i), None)
            ax = fig.add_axes([(0.1 + c * t) / fig_w, y / fig_h, (t - 0.05) / fig_w, (t - 0.05) / fig_h])
            ax.imshow(np.clip(im, 0, 1), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(RED if s in ins else "#c2c2c2")
                sp.set_linewidth(0.8 if s in ins else 0.6)
            ax.set_title(f"{r['id']} · {v15[r['id']]:.3f}", fontsize=6.2, color=INK2, pad=2)
    handles = [Patch(facecolor=rr._hex(c), edgecolor="#666666", linewidth=0.3, label=txt) for c, txt in rr.LEGEND]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
