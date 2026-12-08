#!/usr/bin/env python3
"""Paired per-volume difference of two packages (white paper, Section 9.6): official v15 of package B minus package A
on every validation volume, sorted within each scroll, with the mean change per scroll and overall. The scores can be
those of the deployed masks (test kit) or those of the validation pipeline that a decision rule judged.

    python tools/paired_difference_figure.py --manifest data/val_closed/manifest.csv --labels sheet-wise \\
        --a "package 2=out_p2/scores_sheet-wise.json" --b "package 4=out_p4/scores_sheet-wise.json" \\
        --out docs/figures/p4_vs_p2.png

--a / --b NAME=SCORES: the test kit's scores JSON (per_volume[].composite) or a CSV with columns id and composite
(for example panel_scores_<labels>.csv of scripts/test_model.sh). The manifest gives each volume's scroll. The plotted
differences are written next to the figure as CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"                       # categorical slots 1-2 (validated, white surface)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DPI = 200


def mi(x: float) -> str:
    """Signed value with a typographic minus, as on the axis (the CSV keeps ASCII signs)."""
    return f"{x:+.4f}".replace("-", "\u2212")


def load(path: str) -> dict[str, float]:
    p = Path(path)
    if p.suffix == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        return {str(v["id"]): float(v["composite"]) for v in d["per_volume"]}
    with p.open(newline="", encoding="utf-8") as fh:
        return {r["id"]: float(r["composite"]) for r in csv.DictReader(fh) if r.get("composite") not in (None, "")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--labels", required=True, help="label version, for the axis title")
    ap.add_argument("--a", required=True, help="NAME=SCORES of the reference package")
    ap.add_argument("--b", required=True, help="NAME=SCORES of the package compared with it")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    na, _, fa = a.a.partition("=")
    nb, _, fb = a.b.partition("=")
    sa, sb = load(fa), load(fb)
    rows = list(csv.DictReader(open(a.manifest, newline="", encoding="utf-8")))
    scrolls = list(dict.fromkeys(r["scroll_id"] for r in rows))
    data = []
    for r in rows:
        vid = r["id"]
        assert vid in sa and vid in sb, f"volume {vid} missing in a score file"
        data.append((r["scroll_id"], vid, sa[vid], sb[vid], sb[vid] - sa[vid]))
    colours = dict(zip(scrolls, (BLUE, ORANGE)))
    markers = dict(zip(scrolls, ("o", "s")))
    order = []
    for s in scrolls:
        order += sorted((d for d in data if d[0] == s), key=lambda d: -d[4])
    n = len(order)
    fig_h = 0.9 + 0.205 * n + 0.35 * len(scrolls)
    fig, ax = plt.subplots(figsize=(6.9, fig_h))
    y, ticks, labels, ys = 0.0, [], [], {}
    for s in scrolls:
        sel = [d for d in order if d[0] == s]
        mean = sum(d[4] for d in sel) / len(sel)
        better = sum(d[4] > 0 for d in sel)
        y -= 0.45
        ax.text(0.0, y + 0.08, f"scroll {s} · {len(sel)} volumes · mean {mi(mean)} · better on {better}, worse on "
                f"{len(sel) - better}", transform=ax.get_yaxis_transform(), fontsize=7.6, color=INK, fontweight="bold",
                ha="left", va="bottom", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        y -= 0.55
        for d in sel:
            ys[d[1]] = y
            ax.plot([0, d[4]], [y, y], color=colours[s], linewidth=1.6, solid_capstyle="round", zorder=2)
            ax.scatter([d[4]], [y], s=34, marker=markers[s], color=colours[s], edgecolor="white", linewidth=1.2,
                       zorder=3)
            ticks.append(y)
            labels.append(d[1])
            y -= 1.0
    lo = min(d[4] for d in data)
    hi = max(d[4] for d in data)
    pad = 0.12 * (hi - lo)
    ax.set_xlim(min(lo - pad, -0.01), max(hi + pad, 0.01))
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    for d in data:                                    # direct labels on the largest changes only, right of the mark
        if abs(d[4]) >= 0.015:                        # (a loss is labelled right of the zero line)
            ax.text(max(d[4], 0.0) + 0.012 * span, ys[d[1]], f"{mi(d[4])} ({d[2]:.3f} → {d[3]:.3f})",
                    fontsize=6.6, color=INK2, va="center", ha="left", zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    total = sum(d[4] for d in data) / n
    ax.axvline(0, color=INK2, linewidth=0.9, zorder=1)
    ax.axvline(total, color=INK, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.8, color=INK2)
    ax.set_ylim(y + 0.4, 0.2)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=7, colors=INK2, length=3, color=AXIS)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_xlabel(f"official v15, {nb} minus {na} ({a.labels} labels)", fontsize=7.6, color=INK)
    handles = [Line2D([], [], color=colours[s], marker=markers[s], linewidth=1.6, markersize=5.5,
                      markeredgecolor="white", label=f"scroll {s}") for s in scrolls]
    handles.append(Line2D([], [], color=INK, linewidth=0.9, linestyle=(0, (4, 3)),
                          label=f"mean of all {n} volumes ({mi(total)})"))
    ax.legend(handles=handles, loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=DPI, facecolor="white")
    with open(a.out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["id", "scroll_id", f"v15_{na}", f"v15_{nb}", "difference"])
        for d in order:
            w.writerow([d[1], d[0], f"{d[2]:.6f}", f"{d[3]:.6f}", f"{d[4]:+.6f}"])
    print("wrote", a.out, "and", a.out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
