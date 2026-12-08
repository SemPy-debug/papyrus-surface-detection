#!/usr/bin/env python3
"""Draw the white paper's overview figure (docs/figures/pipeline.png): data and split, training, the shipped
two-model inference, post-processing and scoring, with the facts stated in Sections 2, 3, 5 and 6.

    python tools/pipeline_figure.py --out docs/figures/pipeline.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, INK2, LINE = "#191919", "#555555", "#9aa5b1"
FILL = {"data": "#eef4fb", "train": "#fdf1e9", "infer": "#e9f7f3", "score": "#f3f0fa"}
EDGE = {"data": "#257de0", "train": "#f47230", "infer": "#00a383", "score": "#7b61c9"}
DPI = 200


def box(ax, x, y, w, h, kind, title, lines):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.012", linewidth=1.1,
                                edgecolor=EDGE[kind], facecolor=FILL[kind]))
    ax.text(x + 0.012, y + h - 0.018, title, fontsize=8.6, fontweight="bold", color=INK, va="top", ha="left")
    ax.text(x + 0.012, y + h - 0.058, "\n".join(lines), fontsize=7.1, color=INK2, va="top", ha="left",
            linespacing=1.38)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, linewidth=1.0,
                                 color=LINE, shrinkA=0, shrinkB=0))


def lane(ax, y, h, text):
    ax.text(0.006, y + h / 2, text, rotation=90, fontsize=7.6, color=INK2, va="center", ha="center",
            fontweight="bold")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs/figures/pipeline.png")
    a = ap.parse_args()
    fig = plt.figure(figsize=(10.2, 4.55))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    w, gap, x0 = 0.226, 0.021, 0.022
    xs = [x0 + i * (w + gap) for i in range(4)]
    # training lane
    yt, ht = 0.555, 0.42
    lane(ax, yt, ht, "TRAINING")
    box(ax, xs[0], yt, w, ht, "data", "Data and split by scroll",
        ["786 public CT volumes, mostly 320³",
         "voxels, from 6 scrolls; labels 0 back-",
         "ground, 1 surface, 2 unlabelled",
         "train  757 volumes of 4 scrolls",
         "validation  22 volumes of the held-",
         "   out scrolls 53997 (13) and 44430 (9)",
         "reserve  7 volumes of 44430, opened once",
         "label versions: raw, hole-filled,",
         "   sheet-wise"])
    box(ax, xs[1], yt, w, ht, "train", "Network",
        ["nnU-Net v2, 3d_fullres, ResEnc-L:",
         "6 encoder stages, 32 to 320 feature",
         "maps, 1/3/4/6/6/6 residual blocks,",
         "deep supervision",
         "",
         "encoder initialised from the public",
         "OpenMind MAE checkpoint (self-super-",
         "vised on brain MRI, CC-BY-4.0)",
         "loss: cross-entropy + soft Dice"])
    box(ax, xs[2], yt, w, ht, "train", "Main run, 128³ patches",
        ["4,000 epochs: 230 on a laptop GPU,",
         "the rest on an A100 80 GB",
         "warm-up + poly learning-rate decay",
         "weight EMA from epoch 530",
         "",
         "shipped weights avg5_128:",
         "mean of the epoch-3,600 to 3,900",
         "snapshots and the final weights"])
    box(ax, xs[3], yt, w, ht, "train", "Fine-tunes, 250 epochs each",
        ["start from the final 128³ weights",
         "ft192     192³ patches, 757 volumes",
         "ft192all  192³, 757 + 13 of 53997",
         "ft786     192³, all 786 volumes",
         "ft256     256³, batch 1, 757 volumes",
         "shipped weights wise50: halfway",
         "between the final 128³ weights and",
         "the fine-tune's final weights"])
    for i in range(3):
        arrow(ax, xs[i] + w, yt + ht / 2, xs[i + 1], yt + ht / 2)

    # inference lane
    yi, hi = 0.04, 0.39
    lane(ax, yi, hi, "INFERENCE")
    box(ax, xs[0], yi, w, hi, "infer", "Sliding window",
        ["offline Kaggle notebook, per volume:",
         "tiles of the model's patch size,",
         "step 0.5 (half-tile overlap)",
         "mirroring: 8 axis-flip passes",
         "two T4 GPUs, one shard each;",
         "mirroring switches off if the",
         "time budget runs short"])
    box(ax, xs[1], yi, w, hi, "infer", "Two-model ensemble",
        ["surface probabilities averaged",
         "0.5 / 0.5:",
         "",
         "package 1   avg5_128 + ft192all",
         "package 2   avg5_128 + ft192",
         "package 4   avg5_128 + ft256",
         "package 3   avg5_128 + ft786",
         "   (built, not submitted)",
         "own trained weights only"])
    box(ax, xs[2], yi, w, hi, "infer", "Post-processing",
        ["hysteresis: seeds p ≥ 0.5,",
         "   grown through p ≥ 0.3",
         "remove components < 2,000 voxels",
         "3×3×3 majority filter, 9 passes",
         "1st-place 2×2×2 plug table",
         "   (Apache-2.0, credited)",
         "final removal < 2,000 voxels",
         "chosen with the official scorer"])
    box(ax, xs[3], yi, w, hi, "score", "Output and scoring",
        ["binary surface mask per volume",
         "(uint8 TIFF) in submission.zip",
         "",
         "official metric v15 =",
         "0.30 TopoScore",
         "+ 0.35 SurfaceDice (τ = 2)",
         "+ 0.35 VOI score",
         "validation, reserve, Kaggle"])
    for i in range(3):
        arrow(ax, xs[i] + w, yi + hi / 2, xs[i + 1], yi + hi / 2)
    # weights flow from training to the ensemble
    arrow(ax, xs[3] + w / 2, yt, xs[1] + w / 2 + 0.03, yi + hi)
    ax.text(xs[2] + w * 0.55, (yt + yi + hi) / 2 + 0.03, "shipped weights", fontsize=7, color=INK2,
            ha="center", va="center", style="italic")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=DPI, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
