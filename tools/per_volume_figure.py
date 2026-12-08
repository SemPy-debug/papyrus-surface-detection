#!/usr/bin/env python3
"""Per-volume figure for the white paper: official v15 of several configurations on every validation volume.

    python tools/per_volume_figure.py --manifest data/val_closed/manifest.csv --labels hole-filled \\
        --series "validation configuration (package 2)=post/vm_ens_tta_p1-1205_closed" \\
        --series "package 1 as submitted=post/vm_ft192all_ens_rp22_p1-1205_closed:in-sample=53997" \\
        --series "M7, 1st-place component=post/m7_p1-1205_closed:in-sample=53997,44430" \\
        --out docs/figures/per_volume.png

Each --series is NAME=DIR[:key=KEY][:in-sample=SCROLL,...]. DIR is a score cache of the post-processing tuner or of
score_fixed (DIR/cache/<id>_<key>.json with the official 'composite' = v15), or a CSV with columns id and composite
(for example the panel_scores_<labels>.csv of scripts/test_model.sh). Without key, each volume must have exactly one
cached record. 'in-sample' names the scrolls whose volumes that model was trained on; their points are drawn hollow.

Layout: one row per volume, grouped by scroll in manifest order and sorted within each scroll by the first series
(best first); one marker per series, distinct shapes, set slightly apart vertically within the row so that equal
values stay visible; filled = out of sample, hollow = in-sample. The scroll headers
carry each series' mean over that scroll. The plotted numbers are written next to the figure as CSV.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # categorical slots 1-3 (validated all-pairs, white surface)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS, MARKERS = (BLUE, ORANGE, AQUA), ("o", "s", "D")
PX = 0.75                                                  # points per pixel at 96 dpi
DODGE = 0.24                                               # vertical offset between series, in rows
DPI = 200


def parse_series(text: str) -> dict:
    name, _, rest = text.partition("=")
    parts = rest.split(":")
    s = {"name": name.strip(), "path": Path(parts[0]).expanduser(), "key": None, "insample": set()}
    for p in parts[1:]:
        k, _, v = p.partition("=")
        if k == "key":
            s["key"] = v
        elif k == "in-sample":
            s["insample"] = {x.strip() for x in v.split(",") if x.strip()}
        else:
            raise SystemExit(f"unknown series option {p!r} in {text!r}")
    if not s["name"] or not parts[0]:
        raise SystemExit(f"--series needs NAME=DIR: {text!r}")
    return s


def load_scores(s: dict, ids: list[str]) -> dict[str, float]:
    p = s["path"]
    if p.suffix == ".csv":
        rows = {r["id"]: float(r["composite"]) for r in csv.DictReader(open(p))}
        missing = [i for i in ids if i not in rows]
        if missing:
            raise SystemExit(f"{p}: no score for {missing}")
        return {i: rows[i] for i in ids}
    out = {}
    for i in ids:
        pat = f"{p}/cache/{i}_{s['key']}.json" if s["key"] else f"{p}/cache/{i}_*.json"
        hits = sorted(glob.glob(pat))
        if len(hits) != 1:
            raise SystemExit(f"{s['name']}: {len(hits)} cached records for volume {i} ({pat}); give :key=KEY")
        out[i] = float(json.load(open(hits[0]))["composite"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="manifest CSV with id and scroll_id of the volumes to draw")
    ap.add_argument("--series", action="append", required=True, help="NAME=DIR[:key=KEY][:in-sample=SCROLLS]")
    ap.add_argument("--labels", default="hole-filled", help="label version, for the title")
    ap.add_argument("--out", type=Path, default=Path("docs/figures/per_volume.png"))
    a = ap.parse_args()
    series = [parse_series(t) for t in a.series]
    if len(series) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} series")
    vols = [(r["id"], r["scroll_id"]) for r in csv.DictReader(open(a.manifest))]
    ids = [i for i, _ in vols]
    for s in series:
        s["v"] = load_scores(s, ids)
    scrolls = list(dict.fromkeys(sc for _, sc in vols))

    # rows: scroll blocks in manifest order, best first by the first series
    rows, headers = [], []
    for sc in scrolls:
        block = sorted([i for i, x in vols if x == sc], key=lambda i: -series[0]["v"][i])
        headers.append((len(rows), sc, block))
        rows.extend((i, sc) for i in block)
    gap = 2.0                                               # vertical room for each scroll header
    ypos, y = {}, 0.0
    hdr_y = []
    for start, sc, block in headers:
        y += gap
        hdr_y.append(y - 1.05)
        for i in block:
            ypos[i] = y
            y += 1.0
    height_in = 1.25 + 0.24 * y
    fig, ax = plt.subplots(figsize=(6.8, height_in))
    fig.subplots_adjust(left=0.16, right=0.97, top=1 - 0.95 / height_in, bottom=0.62 / height_in)

    for i, _ in rows:
        vals = [s["v"][i] for s in series]
        ax.plot([min(vals), max(vals)], [ypos[i]] * 2, color=AXIS, lw=1 * PX, zorder=1, solid_capstyle="butt")
    for k, s in enumerate(series):
        for hollow in (False, True):
            dy = (k - (len(series) - 1) / 2) * DODGE   # series side by side within the row, so equal values stay visible
            pts = [(s["v"][i], ypos[i] + dy) for i, sc in rows if (sc in s["insample"]) == hollow]
            if not pts:
                continue
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=(7.5 if MARKERS[k] != "D" else 6.5) ** 2,
                       marker=MARKERS[k], facecolor="white" if hollow else COLORS[k],
                       edgecolor=COLORS[k] if hollow else "white", linewidth=(1.5 if hollow else 1.2), zorder=3 + k)

    ax.set_yticks([ypos[i] for i, _ in rows])
    ax.set_yticklabels([i for i, _ in rows], fontsize=6.5, color=INK2)
    ax.set_ylim(y + 0.2, 0.2)
    lo = min(min(s["v"].values()) for s in series)
    hi = max(max(s["v"].values()) for s in series)
    ax.set_xlim(max(0.0, lo - 0.03), min(1.0, hi + 0.03))
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=INK2, labelsize=7, length=0, pad=4)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.grid(axis="x", color=GRID, lw=1 * PX, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("official v15 = 0.30 TopoScore + 0.35 SurfaceDice (τ = 2) + 0.35 VOI score",
                  fontsize=7.5, color=INK2)
    for (start, sc, block), hy in zip(headers, hdr_y):
        means = []
        for s in series:
            m = sum(s["v"][i] for i in block) / len(block)
            means.append(f"{s['name'].split(',')[0].split('(')[0].strip()} {m:.3f}{'*' if sc in s['insample'] else ''}")
        ax.annotate(f"scroll {sc} ({len(block)} volumes) · means: " + ", ".join(means), (0, hy),
                    xycoords=("axes fraction", "data"), fontsize=7, color=INK, va="center", ha="left",
                    annotation_clip=False)

    handles = [Line2D([], [], ls="", marker=MARKERS[k], markersize=6.5, markerfacecolor=COLORS[k],
                      markeredgecolor="white", label=s["name"]) for k, s in enumerate(series)]
    handles.append(Line2D([], [], ls="", marker="o", markersize=6.5, markerfacecolor="white", markeredgecolor=INK2,
                          markeredgewidth=1.5, label="hollow: in-sample (* in the means)"))
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(-0.18, 1.0), ncol=2,
              labelcolor=INK2, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.3)
    fig.text(0.02, 1 - 0.22 / height_in, f"Official v15 per validation volume ({a.labels} labels, frozen post-processing)", fontsize=8.5,
             color=INK, ha="left", va="top")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=DPI, facecolor="white")
    plt.close(fig)
    with open(a.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "scroll_id", "labels"] + [f"v15 {s['name']}" for s in series]
                   + [f"in-sample {s['name']}" for s in series])
        for i, sc in rows:
            w.writerow([i, sc, a.labels] + [f"{s['v'][i]:.6f}" for s in series]
                       + [int(sc in s["insample"]) for s in series])
    print(f"wrote {a.out} and {a.out.with_suffix('.csv')} ({len(rows)} volumes, {len(series)} series)")
    for s in series:
        print(f"  {s['name']}: mean {sum(s['v'].values()) / len(s['v']):.4f}")


if __name__ == "__main__":
    main()
