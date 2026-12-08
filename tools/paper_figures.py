#!/usr/bin/env python3
"""Figures for the white paper: training curve and validation trend of the self-trained model, from text logs only.

    python tools/paper_figures.py \\
        --logs vm-results/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres/fold_1 \\
        --events logs/vm_events.log \\
        --m7 post/m7_m7_med15_lut_d2k:post/cfgs/m7_med15_lut_d2k.json --manifest data/val_all/manifest.csv \\
        --out docs/figures

Inputs (local copies; nothing is fetched):
  --logs     nnU-Net training_log_*.txt files, or folders holding them. A resumed run writes a new log that repeats
             a few epochs; the later log replaces the earlier one for those epochs. Fine-tune logs go to --ft-logs.
  --events   files with the evaluation lines written by the evaluation loops, for example
               EVALEMA final ep2800 (EMA weights; 4 val CTs, no TTA): P .. | x6: v15 .. | x15: v15 0.5764 topo ..
               EVAL3 final ep2800 (4 val CTs, majority x15 + plug table + final dust): v15 0.5483 topo ..
             (official v15 on the same 4 validation CTs for every snapshot; a later line for the same snapshot
             replaces an earlier one). Snapshots tagged ft* are fine-tune epochs and are drawn after --ft-offset.
  --m7       optional '<scoring dir>:<config>' score cache of the M7 reference model; its mean v15 over --eval-ids
             is drawn as the reference line (otherwise the 'M7 same CTs v15 ...' value quoted in EVAL2 lines).

Outputs (200 dpi PNG, white background, plus the plotted numbers as CSV next to each figure):
  training_curve.png / .csv     loss, pseudo-Dice on sampled validation patches, learning rate per epoch
  validation_trend.png / .csv   official v15 of the snapshots on the 4 validation CTs

The 'pseudo-Dice' is nnU-Net's per-epoch Dice on randomly sampled validation patches; its moving average is the one
nnU-Net computes (0.9 x previous + 0.1 x current). It is unrelated to the exponential moving average of the weights.
Style: one value axis per panel, 2 px lines, ringed markers, hairline grid, labels in text ink.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # categorical slots 1-3 (validated all-pairs)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PX = 0.75                                                  # points per pixel at 96 dpi
DPI = 200
EVAL_IDS = ("3924902780", "3978531923", "1642047701", "2813533679")   # the evaluation loop's 4 CTs (vm/eval_loop.sh)

# ------------------------------------------------------------------------------------------------ training logs
STAMP = r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?): "
RE_EPOCH = re.compile(STAMP + r"Epoch (\d+)\s*$")
RE_LR = re.compile(STAMP + r"Current learning rate: ([0-9.eE+-]+)")
RE_TRAIN = re.compile(STAMP + r"train_loss (\S+)")
RE_VAL = re.compile(STAMP + r"val_loss (\S+)")
RE_DICE = re.compile(STAMP + r"Pseudo dice \[(.*)\]")
RE_TIME = re.compile(STAMP + r"Epoch time: ([0-9.]+) s")
RE_BEST = re.compile(STAMP + r"Yayy! New best EMA pseudo Dice: ([0-9.]+)")
RE_SCHED = re.compile(r"poly decay to epoch (\d+)")
RE_EMA = re.compile(r"EMA \(decay ([0-9.]+)\) (starts from the loaded weights|restored from .* after (\d+) updates)")
RE_PATCH = re.compile(r"'patch_size': \[(\d+), (\d+), (\d+)\]")
RE_SPLIT = re.compile(r"This split has (\d+) training and (\d+) validation cases")


def _floats(text: str) -> list[float]:
    """'[np.float32(0.4562)]' or '[0.4562]' -> [0.4562]"""
    inner = re.findall(r"float\d*\(([-+0-9.eE]+)\)", text)
    if inner:
        return [float(x) for x in inner]
    return [float(x) for x in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", text)]


def parse_log(path: Path) -> dict:
    seg = {"file": path.name, "epochs": {}, "schedule": None, "ema": None, "patch": None, "split": None,
           "best": {}}
    cur = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = RE_EPOCH.match(line)
        if m:
            cur = int(m.group(2))
            seg["epochs"][cur] = {"start": m.group(1)}
            continue
        if seg["schedule"] is None and (m := RE_SCHED.search(line)):
            seg["schedule"] = int(m.group(1))
        if seg["ema"] is None and (m := RE_EMA.search(line)):
            seg["ema"] = {"decay": float(m.group(1)), "start": m.group(2).startswith("starts"),
                          "updates": int(m.group(3)) if m.group(3) else 0}
        if seg["patch"] is None and (m := RE_PATCH.search(line)):
            seg["patch"] = tuple(int(x) for x in m.groups())
        if seg["split"] is None and (m := RE_SPLIT.search(line)):
            seg["split"] = (int(m.group(1)), int(m.group(2)))
        if cur is None:
            continue
        e = seg["epochs"][cur]
        for key, rx in (("lr", RE_LR), ("train", RE_TRAIN), ("val", RE_VAL), ("time", RE_TIME)):
            if (m := rx.match(line)):
                e[key] = float(m.group(2))
        if (m := RE_DICE.match(line)):
            vals = _floats(m.group(2))
            if vals:
                e["dice"] = float(np.mean(vals))
        if (m := RE_BEST.match(line)):
            seg["best"][cur] = float(m.group(2))
    seg["epochs"] = {k: v for k, v in seg["epochs"].items() if all(x in v for x in ("train", "val", "dice"))}
    return seg


def collect_logs(items: list[str]) -> list[Path]:
    files = []
    for it in items:
        p = Path(it).expanduser()
        if p.is_dir():
            files += sorted(p.glob("training_log_*.txt"))
        else:
            files += [Path(x) for x in sorted(glob.glob(str(p)))]
    return files


def stitch(files: list[Path]) -> tuple[dict, list[dict]]:
    """Per-epoch records; for an epoch present in several logs the latest log (by first timestamp) wins."""
    segs = [s for s in (parse_log(f) for f in files) if s["epochs"]]
    segs.sort(key=lambda s: s["epochs"][min(s["epochs"])]["start"])
    epochs = {}
    for i, s in enumerate(segs):
        for k, v in s["epochs"].items():
            epochs[k] = dict(v, segment=i)
    # nnU-Net's moving average of the pseudo-Dice, recomputed over the stitched sequence
    ma = None
    for k in sorted(epochs):
        d = epochs[k]["dice"]
        ma = d if ma is None else 0.9 * ma + 0.1 * d
        epochs[k]["dice_ma"] = ma
    return epochs, segs


def centred_mean(y: np.ndarray, w: int = 25) -> np.ndarray:
    y = np.asarray(y, float)
    c = np.cumsum(np.insert(y, 0, 0.0))
    h = w // 2
    out = np.empty_like(y)
    for i in range(len(y)):
        a, b = max(0, i - h), min(len(y), i + h + 1)
        out[i] = (c[b] - c[a]) / (b - a)
    return out


def style(ax, ylabel):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1 * PX)
    ax.grid(axis="y", color=GRID, linewidth=1 * PX, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=7.5, width=1 * PX, length=3)
    ax.set_ylabel(ylabel, color=INK2, fontsize=8)


def end_labels(ax, x, items, min_gap_pt=9.0):
    """Direct labels at the right end of lines, nudged apart vertically so they never overlap.
    items: (y, text). Labels use the text ink; the line end next to them carries the identity."""
    fig = ax.figure
    fig.canvas.draw()
    px_per_pt = fig.dpi / 72.0
    ys = [ax.transData.transform((x, y))[1] for y, _ in items]
    order = np.argsort(ys)
    placed = []
    for i in order:
        y = ys[i]
        if placed and y - placed[-1][1] < min_gap_pt * px_per_pt:
            y = placed[-1][1] + min_gap_pt * px_per_pt
        placed.append((i, y))
    for i, y in placed:
        ax.annotate(items[i][1], (x, items[i][0]), xytext=(6, (y - ys[i]) / px_per_pt), textcoords="offset points",
                    va="center", ha="left", fontsize=7.5, color=INK, annotation_clip=False)


def focus_limits(values, epochs, start=20, pad=0.06):
    v = np.asarray(values, float)[np.asarray(epochs) >= start]
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, (0.5, 99.5))
    d = (hi - lo) * pad
    return lo - d, hi + d


def boundaries(epochs: dict, segs: list[dict]) -> list[tuple[int, str]]:
    """Epochs where the planned schedule changed or the weight EMA started (read from the log headers)."""
    marks, prev = [], None
    for s in segs:
        first = min(s["epochs"])
        if s["schedule"] and prev is not None and s["schedule"] != prev and first > 50:
            marks.append((first, f"epoch {first}: run resumed with the planned schedule extended from {prev:,} to "
                                 f"{s['schedule']:,} epochs"))
        if s["ema"] and s["ema"]["start"]:
            marks.append((first, f"epoch {first}: exponential moving average of the weights starts "
                                 f"(decay {s['ema']['decay']:g} per iteration)"))
        prev = s["schedule"] or prev
    return marks


def footnote(fig, lines, size=7.0, left_in=0.12, bottom_in=0.08):
    """Wrapped note lines at the bottom of the figure (inside the canvas)."""
    import textwrap
    w_in = fig.get_figwidth() - 2 * left_in
    chars = max(40, int(w_in * 72 / (size * 0.56)))
    text = "\n".join(ln for raw in lines for ln in textwrap.wrap(raw, chars))
    fig.text(left_in / fig.get_figwidth(), bottom_in / fig.get_figheight(), text, fontsize=size, color=INK2,
             ha="left", va="bottom", linespacing=1.3)


def reserve_footnote(fig, lines, size=7.0, left_in=0.12, bottom_in=0.08, xlabel_in=0.42):
    """Grow the figure downwards so the wrapped footnote lines and the x-axis label never overlap; the axes keep
    their size and the top margin keeps its height in inches."""
    import textwrap
    chars = max(40, int((fig.get_figwidth() - 2 * left_in) * 72 / (size * 0.56)))
    n = sum(len(textwrap.wrap(raw, chars)) for raw in lines)
    need = bottom_in + n * size * 1.3 / 72 + xlabel_in
    h0 = fig.get_figheight()
    sp = fig.subplotpars
    have = sp.bottom * h0
    if need > have:
        h = h0 + need - have
        top_in, plot_in = (1 - sp.top) * h0, (sp.top - sp.bottom) * h0
        fig.set_figheight(h)
        fig.subplots_adjust(bottom=need / h, top=(need + plot_in) / h)
        assert abs((1 - (need + plot_in) / h) * h - top_in) < 1e-6


def training_curve(epochs: dict, segs: list[dict], out: Path, ft: dict | None = None, ft_offset: int = 4000):
    ks = np.array(sorted(epochs))
    get = lambda key: np.array([epochs[k].get(key, np.nan) for k in ks])  # noqa: E731
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(6.8, 6.0), sharex=True,
                                     gridspec_kw={"height_ratios": [1.2, 1.0, 0.6]})
    fig.subplots_adjust(left=0.11, right=0.86, top=0.93, bottom=0.17, hspace=0.42)
    train, val, dice, ma, lr = get("train"), get("val"), get("dice"), get("dice_ma"), get("lr")
    a1.plot(ks, train, color=BLUE, lw=0.75 * PX, alpha=0.25)
    a1.plot(ks, val, color=ORANGE, lw=0.75 * PX, alpha=0.25)
    a1.plot(ks, centred_mean(train), color=BLUE, lw=2 * PX, solid_capstyle="round", label="training")
    a1.plot(ks, centred_mean(val), color=ORANGE, lw=2 * PX, solid_capstyle="round", label="validation")
    a2.plot(ks, dice, color=BLUE, lw=0.75 * PX, alpha=0.25)
    a2.plot(ks, ma, color=BLUE, lw=2 * PX, solid_capstyle="round")
    a3.plot(ks, lr, color=BLUE, lw=2 * PX, solid_capstyle="round")
    xmax = ks[-1]
    if ft:
        fk = np.array(sorted(ft)) + ft_offset
        fget = lambda key: np.array([ft[k].get(key, np.nan) for k in sorted(ft)])  # noqa: E731
        a1.plot(fk, centred_mean(fget("train")), color=BLUE, lw=2 * PX)
        a1.plot(fk, centred_mean(fget("val")), color=ORANGE, lw=2 * PX)
        a2.plot(fk, fget("dice_ma"), color=BLUE, lw=2 * PX)
        a3.plot(fk, fget("lr"), color=BLUE, lw=2 * PX)
        for ax in (a1, a2, a3):
            ax.axvline(ft_offset, color=AXIS, lw=1 * PX)
        xmax = fk[-1]
    style(a1, "loss (lower is better)")
    style(a2, "pseudo-Dice")
    style(a3, "learning rate")
    if ft:
        fs = np.array(sorted(ft)) + 20      # fine-tune epochs pass the start filter of focus_limits
        ftr, fva = centred_mean(fget("train")), centred_mean(fget("val"))
        a1.set_ylim(*focus_limits(np.r_[train, val, ftr, fva], np.r_[ks, ks, fs, fs]))
        a2.set_ylim(*focus_limits(np.r_[dice, fget("dice_ma")], np.r_[ks, fs]))
        a3.set_ylim(0, max(np.nanmax(lr), np.nanmax(fget("lr"))) * 1.15)
    else:
        a1.set_ylim(*focus_limits(np.r_[train, val], np.r_[ks, ks]))
        a2.set_ylim(*focus_limits(dice, ks))
        a3.set_ylim(0, np.nanmax(lr) * 1.15)
    planned = max((s["schedule"] or 0) for s in segs)
    a3.set_xlim(0, max(xmax, planned) * 1.06 if planned else xmax * 1.06)
    a1.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK2,
              handlelength=1.6, borderaxespad=0.2)
    a1.set_title("Loss (thin: per epoch; thick: centred 25-epoch mean)", fontsize=8, color=INK, loc="right")
    a2.set_title("Pseudo-Dice on sampled validation patches (thin: per epoch; thick: nnU-Net moving average)",
                 fontsize=8, color=INK, loc="left")
    a3.set_title("Learning rate (linear warm-up, then polynomial decay)", fontsize=8, color=INK, loc="left")
    a3.set_xlabel("epoch", color=INK2, fontsize=8)
    notes = []
    for j, (ep, text) in enumerate(boundaries(epochs, segs)):
        tag = "ABCDEFGH"[j]
        for ax in (a1, a2, a3):
            ax.axvline(ep, color=AXIS, lw=1 * PX, zorder=0)
        for ax in (a2, a3):
            ax.annotate(tag, (ep, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -2),
                        textcoords="offset points", fontsize=7, color=INK2, va="top", ha="left")
        notes.append(f"{tag}: {text}.")
    if planned and ks[-1] + 1 < planned:
        notes.append(f"The log copy ends after {ks[-1] + 1:,} of {planned:,} epochs.")
    elif planned:
        notes.append(f"All {planned:,} planned epochs are in the logs (nnU-Net counts epochs from 0 to {planned - 1:,}).")
    if ft:
        notes.append(f"Right of epoch {ft_offset:,}: the 192\u00b3 fine-tune ft192 ({len(ft)} epochs) from the final 128\u00b3 "
                     f"weights. Its losses and pseudo-Dice come from 192\u00b3 patches, so their level is not comparable "
                     f"with the 128\u00b3 run's.")
    reserve_footnote(fig, notes)
    if ft:
        a2.annotate("192\u00b3 fine-tune", (ft_offset, 0), xycoords=("data", "axes fraction"), xytext=(3, 3),
                    textcoords="offset points", fontsize=7, color=INK2, va="bottom", ha="left")
        fx, fma, flr = fk[-1], fget("dice_ma"), fget("lr")
        end_labels(a1, fx, [(ftr[-1], "training"), (fva[-1], "validation")])
        end_labels(a2, fx, [(fma[-1], f"{fma[-1]:.3f}")])
        end_labels(a3, fx, [(flr[-1], f"{flr[-1]:.5f}")])
    else:
        end_labels(a1, ks[-1], [(centred_mean(train)[-1], "training"), (centred_mean(val)[-1], "validation")])
        end_labels(a2, ks[-1], [(ma[-1], f"{ma[-1]:.3f}")])
        end_labels(a3, ks[-1], [(lr[-1], f"{lr[-1]:.5f}")])
    footnote(fig, notes)
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "learning_rate", "train_loss", "val_loss", "pseudo_dice", "pseudo_dice_moving_average",
                    "epoch_time_s", "log"])
        for k in ks:
            e = epochs[k]
            w.writerow([k, e.get("lr", ""), e["train"], e["val"], e["dice"], round(e["dice_ma"], 6),
                        e.get("time", ""), segs[e["segment"]]["file"]])


def check_moving_average(epochs: dict, segs: list[dict]) -> tuple[int, float]:
    """Compare the recomputed moving average with nnU-Net's 'New best EMA pseudo Dice' lines (4 decimals)."""
    diffs = [abs(round(epochs[k]["dice_ma"], 4) - v) for s in segs for k, v in s["best"].items() if k in epochs]
    return len(diffs), (max(diffs) if diffs else float("nan"))


# ------------------------------------------------------------------------------------------------ evaluation lines
RE_TAG = re.compile(r"\b(EVALEMA|EVAL3|EVAL2) (\S+) ep(\d+)\b")
RE_TERMS = r"v15 ([0-9.]+) topo ([0-9.]+) sdice ([0-9.]+) voi ([0-9.]+)"
RE_X6 = re.compile(r"x6: " + RE_TERMS)
RE_X15 = re.compile(r"x15: " + RE_TERMS)
RE_PLAIN = re.compile(r"\): " + RE_TERMS)
RE_M7 = re.compile(r"M7 same CTs v15 ([0-9.]+)")
SERIES = {  # key: (label, colour) in fixed slot order; xN = N majority passes in the post-processing
    "ema_x15": ("EMA weights, x15", BLUE),
    "ema_x6": ("EMA weights, x6", ORANGE),
    "raw_x15": ("raw weights, x15", AQUA),
}


def load_evals(paths: list[Path], ft_offset: int):
    rows, m7_x6 = {}, None
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8", errors="replace").splitlines():
            m = RE_TAG.search(line)
            if not m:
                continue
            kind, tag, ep = m.group(1), m.group(2), int(m.group(3))
            x = ep + (ft_offset if tag.startswith("ft") else 0)
            if kind == "EVAL2":
                if (r := RE_M7.search(line)):
                    m7_x6 = float(r.group(1))
                continue
            if kind == "EVALEMA":
                for key, rx in (("ema_x6", RE_X6), ("ema_x15", RE_X15)):
                    if (r := rx.search(line)):
                        rows[(key, tag, ep)] = (x, *map(float, r.groups()))
            elif kind == "EVAL3" and (r := RE_PLAIN.search(line)):
                rows[("raw_x15", tag, ep)] = (x, *map(float, r.groups()))
    series = {}
    for (key, tag, ep), vals in sorted(rows.items(), key=lambda kv: kv[1][0]):
        series.setdefault(key, []).append((tag, ep) + vals)
    return series, m7_x6


def m7_reference(spec: str | None, ids) -> float | None:
    if not spec:
        return None
    import sys
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from nnunet_comparison.sheet_postprocess import PostConfig
    out_dir, cfg = spec.split(":", 1)
    key = PostConfig.from_dict(json.loads(Path(cfg).read_text())).to_json()
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    vals = []
    for cid in ids:
        f = Path(out_dir, "cache", f"{cid}_{h}.json")
        if not f.exists():
            raise SystemExit(f"--m7: no cached score for {cid} ({f})")
        vals.append(json.loads(f.read_text())["composite"])
    return float(np.mean(vals))


def scrolls_of(manifest: str | None, ids) -> str:
    if not manifest:
        return ""
    with open(manifest, newline="", encoding="utf-8-sig") as f:
        sc = sorted({r["scroll_id"] for r in csv.DictReader(f) if r["id"] in ids})
    return ("scroll " + ", ".join(sc)) if sc else ""


def validation_trend(series: dict, out: Path, ref: tuple[float, str] | None, n_ids: int, scroll_txt: str,
                     ft_offset: int):
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    fig.subplots_adjust(left=0.10, right=0.79, top=0.80, bottom=0.14)
    if ref:
        ax.axhline(ref[0], color=INK2, lw=1 * PX)
        ax.annotate(ref[1], (0, ref[0]), xycoords="data", xytext=(3, 3), textcoords="offset points", fontsize=7,
                    color=INK2, va="bottom")
    ends = []
    for key in ("ema_x15", "ema_x6", "raw_x15"):
        if key not in series:
            continue
        xs = np.array([r[2] for r in series[key]])
        ys = np.array([r[3] for r in series[key]])
        label, colour = SERIES[key]
        ax.plot(xs, ys, color=colour, lw=2 * PX, solid_joinstyle="round", solid_capstyle="round", label=label)
        ax.plot(xs[-1:], ys[-1:], color=colour, lw=0, marker="o", ms=8 * PX, mec="white", mew=2 * PX)
        ends.append((xs[-1], ys[-1], f"{ys[-1]:.4f} {label.replace(' weights,', '')}"))
    xmax = max(r[2] for s in series.values() for r in s)
    if xmax > ft_offset:
        ax.axvline(ft_offset, color=AXIS, lw=1 * PX)
        ax.annotate("fine-tune", (ft_offset, 0), xycoords=("data", "axes fraction"), xytext=(3, 3),
                    textcoords="offset points", fontsize=7, color=INK2)
    style(ax, f"official v15, mean of {n_ids} CTs")
    ax.set_xlabel("epoch (snapshot)", color=INK2, fontsize=8)
    ax.set_xlim(0, max(xmax * 1.03, 500))
    lo = min(r[3] for s in series.values() for r in s)
    hi = max([r[3] for s in series.values() for r in s] + ([ref[0]] if ref else []))
    ax.set_ylim(lo - 0.02, hi + 0.03)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, labelcolor=INK2,
              handlelength=1.6, columnspacing=1.2, borderaxespad=0.2)
    where = f"{n_ids} validation CTs" + (f" of {scroll_txt}" if scroll_txt else "")
    ax.set_title(f"Official v15 of training snapshots on {where} (raw labels, no mirroring)", fontsize=8,
                 color=INK, loc="left", pad=22)
    if ends:
        x_last = max(e[0] for e in ends)
        end_labels(ax, x_last, [(y, t) for _, y, t in ends])
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "tag", "epoch", "x", "v15", "toposcore", "surface_dice", "voi_score"])
        for key in ("ema_x15", "ema_x6", "raw_x15"):
            for tag, ep, x, v, t, s_, voi in series.get(key, []):
                w.writerow([key, tag, ep, x, v, t, s_, voi])
        if ref:
            w.writerow(["reference", ref[1], "", "", ref[0], "", "", ""])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", nargs="+", required=True, help="training_log_*.txt files or folders")
    ap.add_argument("--ft-logs", nargs="*", default=[], help="fine-tune training logs (drawn after --ft-offset)")
    ap.add_argument("--events", nargs="+", required=True, help="files with EVALEMA / EVAL3 lines")
    ap.add_argument("--m7", help="'<scoring dir>:<config>' of the M7 reference for the reference line")
    ap.add_argument("--eval-ids", nargs="*", default=list(EVAL_IDS))
    ap.add_argument("--manifest", help="manifest CSV, to name the scroll(s) of --eval-ids in the title")
    ap.add_argument("--ft-offset", type=int, default=4000)
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlepad": 6})
    files = collect_logs(a.logs)
    if not files:
        raise SystemExit("no training logs found")
    epochs, segs = stitch(files)
    ft = stitch(collect_logs(a.ft_logs))[0] if a.ft_logs else None
    training_curve(epochs, segs, a.out / "training_curve.png", ft, a.ft_offset)
    n, worst = check_moving_average(epochs, segs)
    ks = sorted(epochs)
    print(f"training curve: {len(files)} logs, epochs {ks[0]}-{ks[-1]} ({len(ks)} complete epochs); "
          f"moving average vs {n} 'New best' log lines: max difference {worst:.4f}")
    for s in segs:
        e = sorted(s["epochs"])
        print(f"  {s['file']}: epochs {e[0]}-{e[-1]}, schedule {s['schedule']}, EMA {s['ema']}, patch {s['patch']}")
    series, m7_x6 = load_evals([Path(p).expanduser() for p in a.events], a.ft_offset)
    if not series:
        raise SystemExit("no EVALEMA / EVAL3 lines found")
    m7 = m7_reference(a.m7, a.eval_ids)
    ref = None
    # M7 is the public nnU-Net member of the 1st-place ensemble, not the whole 1st-place solution
    if m7 is not None:
        ref = (m7, f"M7 (1st-place ensemble member), x15, same CTs: {m7:.4f} (trained on these CTs)")
    elif m7_x6 is not None:
        ref = (m7_x6, f"M7 (1st-place ensemble member), x6, same CTs: {m7_x6:.4f} (trained on these CTs)")
    validation_trend(series, a.out / "validation_trend.png", ref, len(a.eval_ids),
                     scrolls_of(a.manifest, a.eval_ids), a.ft_offset)
    for key, rows in series.items():
        print(f"validation trend: {key}: {len(rows)} snapshots, ep {rows[0][1]}-{rows[-1][1]}, "
              f"last v15 {rows[-1][3]:.4f}, best {max(r[3] for r in rows):.4f}")
    if ref:
        print(f"reference line: {ref[1]}")
    print("wrote", a.out / "training_curve.png", a.out / "validation_trend.png")


if __name__ == "__main__":
    main()
