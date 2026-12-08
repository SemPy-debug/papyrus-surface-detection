#!/usr/bin/env python3
"""Visual review panels for papyrus-surface predictions: CT, label, prediction, error map and predicted sheets.

One PNG per volume at 200 dpi. The header is wrapped to the figure width, so the tag, volume, scroll, label version
and every metric stay inside the image. All panels share one colour legend (the colours of the development
repository's interactive viewer, which is not part of this repository):

    teal          surface: labelled (label column), predicted (prediction column), both = correct (error column)
    orange        extra surface: predicted where the label is background (false positive, scored region)
    yellow        missed surface: labelled, not predicted (false negative)
    purple        unlabelled (label 2), not scored; light purple = predicted inside the unlabelled region

Prediction source (one of):
    --prob DIR --config CFG   <id>.npy probabilities, post-processed here exactly as the tuner scores them
    --masks DIR               <id>.tif binary masks as deployed; no post-processing is applied

Slices (--slices):
    interior  (default) per axis: the centre slice of the scored region and the slice whose error rate (FP + FN per
              scored voxel) is closest to the median slice error rate, chosen among slices at least
              max(2 x --margin, 10% of the axis) away from the centre slice so the two rows differ; both stay at least
              --margin voxels inside the scored extent (when the extent is wide enough), so no face slice is drawn
    centre | median   one of the two per axis
    worst     per axis the slice with the most scored errors (often a face slice; for debugging only)
    fixed     the slices given with --fixed, e.g. z=160,y=232,x=150 (any axes, any number); --fixed alone implies it

Official scores (--scores DIR:CONFIG or FILE.csv): v15, TopoScore, SurfaceDice, VOI score, VOI split/merge and the
TopoScore feature counts (matched / predicted / true per dimension) from the tuner's score cache, or from a CSV with
those columns (for example a volumes.csv written by this script).

Label-version guard: the label version drawn (raw or hole-filled; from the label path or --labels) must equal the
version the scores were computed on (--scores-labels, the CSV 'labels' column, or the score path), and the true Betti
counts recomputed from the drawn label (nnunet_comparison.topo_proxy, the scorer's octant convention) must equal the
cached true counts. A mismatch stops the run before anything is drawn; --allow-label-mismatch draws the panel with
the scores withheld and the mismatch printed instead. The predicted Betti counts of the drawn mask are compared with
the cached ones as well, a consistency check that the panel draws the mask that was scored (equal counts are
necessary, not sufficient); if they differ, the scores belong to another mask and are withheld
(--allow-mask-mismatch prints them anyway).

Second prediction on identical slices (--compare-prob DIR [--compare-config CFG] or --compare-masks DIR, with
--compare-name and --compare-scores): writes <id>_vs_<name>.png next to <id>.png.

Gallery: every run merges its volumes into <out>/volumes.csv (one row per volume; rows of other volumes are kept) and
rewrites <out>/index.md, <out>/index.html and <out>/summary.txt sorted by official v15 (best first).

Volumes without a label (manifest 'label' empty, or --no-labels) are drawn as CT, prediction and sheets only.

    python tools/render_review.py --manifest data/val_closed/manifest.csv --prob prob/final \\
        --config post/cfgs/final.json --scores post/final_closed:post/cfgs/final.json \\
        --compare-prob prob/m7 --compare-name M7 --out review/final --tag "final model"
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import html
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------------------------------------- legend
# One legend for every panel (surface, extra, missed, ignored); the colours of the development viewer (not shipped).
SURFACE = np.array((45, 198, 198), np.float32) / 255     # teal
EXTRA = np.array((237, 115, 66), np.float32) / 255       # orange
MISSED = np.array((255, 204, 71), np.float32) / 255      # yellow
IGNORED = np.array((131, 115, 157), np.float32) / 255    # purple
IGNORED_PRED = 0.5 * IGNORED + 0.5                       # light purple: predicted inside the unlabelled region
LEGEND = (
    (SURFACE, "surface; correct (error map)"),
    (EXTRA, "extra (false positive)"),
    (MISSED, "missed (false negative)"),
    (IGNORED, "unlabelled, not scored"),
    (IGNORED_PRED, "predicted in unlabelled region"),
)
SHEET_COLOURS = np.random.default_rng(7).uniform(0.25, 1.0, size=(4096, 3)).astype(np.float32)

AXIS_NAME = ("z", "y", "x")
VIEW_NAME = ("axial", "coronal", "sagittal")
IMAGE_AXES = ("rows y, columns x", "rows z, columns x", "rows z, columns y")
TERMS = ("composite", "toposcore", "surface_dice", "voi_score")
COUNT_DIMS = (("0", "components"), ("1", "tunnels"), ("2", "cavities"))


def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(round(float(v) * 255)) for v in c)


# ---------------------------------------------------------------------------------------------------------- tiles
def gray(ct2d: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(ct2d, (1, 99.5))
    g = np.clip((ct2d.astype(np.float32) - lo) / max(float(hi - lo), 1.0), 0, 1)
    return np.repeat(g[..., None], 3, axis=2)


def blend(base: np.ndarray, mask: np.ndarray, colour, alpha: float) -> np.ndarray:
    out = base.copy()
    if mask is not None and mask.any():
        out[mask] = (1 - alpha) * out[mask] + alpha * np.asarray(colour, np.float32)
    return out


def tile(kind: str, g: np.ndarray, lab, pred, comp) -> np.ndarray:
    """One RGB tile. lab is None for an unlabelled volume."""
    ign = (lab == 2) if lab is not None else None
    if kind == "ct":
        return g
    if kind == "label":
        return blend(blend(g, ign, IGNORED, 0.32), lab == 1, SURFACE, 0.75)
    if kind == "prediction":
        return blend(blend(g, ign, IGNORED, 0.32), pred, SURFACE, 0.75)
    if kind == "error":
        gt, known = lab == 1, lab != 2
        out = blend(g * 0.35, ign, IGNORED, 0.45)
        out = blend(out, ign & pred, IGNORED_PRED, 0.75)
        out[pred & gt] = SURFACE
        out[pred & ~gt & known] = EXTRA
        out[~pred & gt] = MISSED
        return out
    if kind == "sheets":
        out = g * 0.30
        m = comp > 0
        if m.any():
            out[m] = SHEET_COLOURS[comp[m] % len(SHEET_COLOURS)]
        return out
    raise ValueError(kind)


COLUMN_TITLE = {
    "ct": "CT",
    "label": "label",
    "prediction": "prediction",
    "error": "error map",
    "sheets": "predicted sheets in the scored region (26-connected, one colour each)",
}


# ---------------------------------------------------------------------------------------------------------- slices
@dataclass
class Slice:
    axis: int
    index: int
    why: str

    def label(self) -> str:
        return f"{VIEW_NAME[self.axis]} {AXIS_NAME[self.axis]}={self.index}\n{self.why}"


def parse_fixed(text: str) -> list[tuple[int, int]]:
    out = []
    for part in re.split(r"[,\s]+", text.strip()):
        if not part:
            continue
        m = re.fullmatch(r"([zyx012])\s*[=:]?\s*(\d+)", part)
        if not m:
            raise SystemExit(f"--fixed: cannot read {part!r}; use e.g. z=160,y=232,x=150")
        a = m.group(1)
        out.append(("zyx".index(a) if a in "zyx" else int(a), int(m.group(2))))
    return out


def choose_slices(mode: str, shape, known, errors, pred, fixed=(), margin: int = 12) -> list[Slice]:
    """known/errors are None for an unlabelled volume (centre of the predicted voxels is used instead)."""
    if mode == "fixed":
        if not fixed:
            raise SystemExit("--slices fixed needs --fixed, e.g. z=160,y=232,x=150")
        out = []
        for ax, k in fixed:
            if not 0 <= k < shape[ax]:
                raise SystemExit(f"--fixed {AXIS_NAME[ax]}={k} is outside 0..{shape[ax] - 1}")
            out.append(Slice(ax, k, "fixed slice"))
        return out
    out = []
    weight = known if known is not None else pred
    for ax in range(3):
        other = tuple(i for i in range(3) if i != ax)
        k = weight.sum(axis=other).astype(np.int64)
        n = shape[ax]
        min_sep = max(2 * margin, n // 10)                 # interior mode: centre and median rows must differ
        if k.max() == 0:
            out.append(Slice(ax, n // 2, "volume centre (nothing to weight)"))
            continue
        e = errors.sum(axis=other).astype(np.int64) if errors is not None else None
        if mode == "worst":
            if e is None or e.max() == 0:
                out.append(Slice(ax, n // 2, "volume centre"))
            else:
                i = int(np.argmax(e))
                out.append(Slice(ax, i, f"most scored errors ({int(e[i])})"))
            continue
        full = np.nonzero(k >= 0.5 * k.max())[0]          # slices with at least half the largest scored area
        lo, hi = int(full.min()), int(full.max())
        a, b = lo + margin, hi - margin
        if a > b:
            a, b = lo, hi
        cand = full[(full >= a) & (full <= b)]
        if cand.size == 0:
            cand = full
        cum = np.cumsum(k)
        centre = int(np.searchsorted(cum, cum[-1] / 2.0))
        centre = int(cand[np.argmin(np.abs(cand - centre))])
        what = "scored region" if known is not None else "predicted voxels"
        if mode in ("interior", "centre"):
            out.append(Slice(ax, centre, f"centre of the {what}"))
        if mode in ("interior", "median"):
            if e is None:
                if mode == "median":
                    out.append(Slice(ax, centre, f"centre of the {what} (no label)"))
                continue
            rate = e[cand] / np.maximum(k[cand], 1)
            target = float(np.median(rate))
            order = np.argsort(np.abs(rate - target), kind="stable")
            pick = order[0]
            if mode == "interior":
                # the slice nearest the median error rate among those at least min_sep from the centre slice; if the
                # extent is too narrow for that, any slice other than the centre
                far = [j for j in order if abs(int(cand[j]) - centre) >= min_sep]
                if far:
                    pick = far[0]
                elif int(cand[pick]) == centre and len(order) > 1:
                    pick = order[1]
            i = int(cand[pick])
            r, med = f"{float(rate[pick]):.3f}", f"{target:.3f}"
            why = (f"median error rate ({r} per scored voxel)" if r == med else
                   f"near-median error rate ({r} per scored voxel; median {med})")
            out.append(Slice(ax, i, why))
    return out


# ---------------------------------------------------------------------------------------------------------- scores
def label_version_from_path(path) -> str:
    s = str(path).lower().replace("\\", "/")
    if re.search(r"(^|[/_.\-])(closed|hole-?filled|holefill(ed)?|filled)([/_.\-]|$)", s):
        return "hole-filled"
    if re.search(r"(^|[/_.\-])raw([/_.\-]|$)", s) or re.search(r"(^|/)val2?_raw(/|$)", s):
        return "raw"
    return "unknown"


def normalise_version(v: str | None) -> str:
    if not v:
        return "unknown"
    v = v.strip().lower()
    if v in ("closed", "hole-filled", "holefilled", "filled", "hole_filled"):
        return "hole-filled"
    if v == "raw":
        return "raw"
    return "unknown"


def config_hash(cfg_path: Path) -> str:
    from nnunet_comparison.sheet_postprocess import PostConfig
    key = PostConfig.from_dict(json.loads(Path(cfg_path).read_text())).to_json()
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


ALIASES = {"composite": ("composite", "v15"), "toposcore": ("toposcore", "topo"),
           "surface_dice": ("surface_dice", "sdice"), "voi_score": ("voi_score", "voi"),
           "voi_split": ("voi_split",), "voi_merge": ("voi_merge",)}


def read_score_csv(path: Path) -> dict[str, dict]:
    res = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cid = r.get("id") or r.get("case_id") or r.get("volume")
            if not cid:
                continue
            d = {}
            for key, names in ALIASES.items():
                for nm in names:
                    if _num(r.get(nm)) is not None:
                        d[key] = _num(r[nm])
                        break
            if "composite" not in d:
                continue
            topo = {}
            for k, _ in COUNT_DIMS:
                vals = [_num(r.get(f"b{k}_{w}")) for w in ("matched", "predicted", "truth")]
                if all(v is not None for v in vals):
                    topo[k] = {"matched": int(vals[0]), "predicted": int(vals[1]), "truth": int(vals[2])}
            if topo:
                d["topology_by_dimension"] = topo
            if r.get("labels"):
                d["labels"] = normalise_version(r["labels"])
            res[str(cid)] = d
    return res


@dataclass
class ScoreSource:
    spec: str
    scores: dict
    version: str          # label version the scores were computed on ('unknown' if not declared)
    name: str             # short description for headers

    @classmethod
    def load(cls, spec: str | None, declared: str = "auto"):
        if not spec:
            return None
        p = Path(spec)
        if spec.lower().endswith(".csv") and p.is_file():
            scores = read_score_csv(p)
            name = p.name if p.parent.name in ("", ".") else f"{p.parent.name}/{p.name}"
            path_for_version = spec
        else:
            if ":" not in spec:
                raise SystemExit(f"--scores {spec!r}: expected '<scoring dir>:<config json>' or a .csv file")
            out_dir, cfg_path = spec.split(":", 1)
            h = config_hash(Path(cfg_path))
            scores = {}
            for f in sorted(Path(out_dir, "cache").glob(f"*_{h}.json")):
                scores[f.name.rsplit("_", 1)[0]] = json.loads(f.read_text())
            name = f"{Path(out_dir).name} cache, config {Path(cfg_path).name} ({h})"
            path_for_version = out_dir
            if not scores:
                print(f"warning: no cached scores for config hash {h} in {out_dir}/cache", flush=True)
        version = normalise_version(declared) if declared and declared != "auto" else label_version_from_path(
            path_for_version)
        return cls(spec, scores, version, name)


def counts_of(entry: dict | None, what: str):
    if not entry or "topology_by_dimension" not in entry:
        return None
    t = entry["topology_by_dimension"]
    try:
        return tuple(int(t[k][what]) for k, _ in COUNT_DIMS)
    except (KeyError, TypeError, ValueError):
        return None


def betti_counts(mask: np.ndarray, lab: np.ndarray):
    """(b0, b1, b2) summed over the scorer's octants (ignored voxels count as background); None if unavailable."""
    try:
        from nnunet_comparison.topo_proxy import betti_tiles
    except ImportError:
        return None
    return tuple(int(x) for x in betti_tiles(mask, lab))


WITHHELD = ("mismatch", "mask differs")


@dataclass
class Guard:
    status: str = "no scores"      # ok | mismatch | mask differs | unverified | no scores
    text: str = "no official scores given"
    mask_check: str = ""
    entry: dict | None = None      # scores to print (None when withheld)


def check_scores(src: ScoreSource | None, cid: str, drawn_version: str, truth_c, pred_c, allow: bool,
                 allow_mask: bool = False) -> Guard:
    if src is None:
        return Guard()
    entry = src.scores.get(cid)
    if entry is None:
        return Guard("no scores", f"no official scores for {cid} in {src.name}")
    src_version = entry.get("labels") or src.version
    problems, notes = [], []
    if "unknown" not in (drawn_version, src_version) and drawn_version != src_version:
        problems.append(f"scores were computed on {src_version} labels but the panel draws {drawn_version} labels")
    cached_truth = counts_of(entry, "truth")
    if cached_truth is not None and truth_c is not None:
        if cached_truth != truth_c:
            problems.append("true Betti counts differ: scores %s, drawn label %s"
                            % ("/".join(map(str, cached_truth)), "/".join(map(str, truth_c))))
        else:
            notes.append("true Betti counts %s match the drawn label" % "/".join(map(str, truth_c)))
    mask_check = "drawn mask not checked against the scored mask (no predicted Betti counts in the score source)"
    cached_pred = counts_of(entry, "predicted")
    if cached_pred is not None and pred_c is not None:
        if cached_pred == pred_c:
            mask_check = "predicted Betti counts %s of the drawn mask match the scored mask" % "/".join(map(str, pred_c))
        else:
            mask_check = ("drawn mask differs from the scored mask: predicted Betti counts %s drawn vs %s scored"
                          % ("/".join(map(str, pred_c)), "/".join(map(str, cached_pred))))
    version_text = f"scores on {src_version} labels" if src_version != "unknown" else "score label version not declared"
    if problems:
        text = "LABEL MISMATCH: " + "; ".join(problems)
        if not allow:
            raise SystemExit(f"{cid}: {text} ({src.name}). Use matching labels/scores or --allow-label-mismatch.")
        return Guard("mismatch", text, mask_check, None)
    if mask_check.startswith("drawn mask differs") and not allow_mask:
        return Guard("mask differs", "the scores belong to a different mask (--allow-mask-mismatch prints them)",
                     mask_check, None)
    status = "ok" if (src_version != "unknown" or cached_truth is not None) else "unverified"
    return Guard(status, "; ".join([version_text] + notes), mask_check, entry)


# ---------------------------------------------------------------------------------------------------------- masks
def cfg_summary(cfg) -> str:
    parts = [f"hysteresis {cfg.t_high:g}/{cfg.t_low:g}" if cfg.t_low < cfg.t_high else f"threshold {cfg.t_high:g}"]
    if cfg.min_size > 1:
        parts.append(f"dust {cfg.min_size}" + (" (6-connected)" if cfg.dust_conn == 6 else ""))
    if cfg.median_iter:
        parts.append(f"{cfg.median_iter} majority passes" + (f" (k={cfg.median_k})" if cfg.median_k != 14 else ""))
    if cfg.topo_levels:
        parts.append("topology-guided levels " + "/".join(map(str, cfg.topo_levels)))
    if cfg.split_core > 0:
        parts.append(f"bridge cut {cfg.split_core:g}")
    if cfg.close_r > 0:
        parts.append(f"closing r={cfg.close_r:g}" + (" guarded" if cfg.close_guard else ""))
    if cfg.plane_fill:
        parts.append("plane fill")
    if cfg.fill3d:
        parts.append("3-D hole fill")
    if cfg.thicken_p >= 0:
        parts.append(f"thicken p>={cfg.thicken_p:g}")
    if cfg.plug6:
        parts.append("6-plug")
    if cfg.lut_plug:
        parts.append("2x2x2 plug table")
    if cfg.dust_after > 0:
        parts.append(f"final dust {cfg.dust_after}")
    return ", ".join(parts)


@dataclass
class Source:
    """Where one prediction comes from: probabilities + post-processing, or deployed masks."""
    name: str
    prob: Path | None = None
    cfg_path: Path | None = None
    masks: Path | None = None
    cfg: object = None
    describe: str = ""

    def __post_init__(self):
        if self.prob is not None:
            from nnunet_comparison.sheet_postprocess import PostConfig
            if self.cfg_path is None:
                raise SystemExit(f"{self.name}: --config is required with probabilities")
            self.cfg = PostConfig.from_dict(json.loads(Path(self.cfg_path).read_text()))
            self.describe = f"{self.prob.name} probabilities, post-processed here: {cfg_summary(self.cfg)}"
        elif self.masks is not None:
            self.describe = (f"deployed masks from {self.masks.parent.name}/{self.masks.name} "
                             "(no post-processing applied here)")
        else:
            raise SystemExit(f"{self.name}: give probabilities (--prob) or masks (--masks)")

    def path(self, cid: str) -> Path | None:
        if self.prob is not None:
            p = self.prob / f"{cid}.npy"
            return p if p.exists() else None
        for ext in (".tif", ".tiff"):
            p = self.masks / f"{cid}{ext}"
            if p.exists():
                return p
        return None

    def load(self, cid: str) -> np.ndarray:
        p = self.path(cid)
        if self.prob is not None:
            from nnunet_comparison.sheet_postprocess import postprocess
            return postprocess(np.load(p).astype(np.float32), self.cfg).astype(bool)
        m = tifffile.imread(p)
        vals = np.unique(m)
        if not set(vals.tolist()) <= {0, 1}:
            raise SystemExit(f"{p}: a deployed mask must hold only 0 and 1, found {vals[:8].tolist()}")
        return m.astype(bool)


@dataclass
class Stats:
    comp: np.ndarray
    precision: float | None = None
    recall: float | None = None
    sheets_pred: int = 0
    sheets_true: int | None = None
    merged: int | None = None
    largest: float | None = None
    pred_counts: tuple | None = None


def mask_stats(pred: np.ndarray, lab, min_overlap: int, gl=None) -> Stats:
    import cc3d
    known = (lab != 2) if lab is not None else np.ones(pred.shape, bool)
    comp = cc3d.connected_components(pred & known, connectivity=26)   # scored region only, as the metric sees it
    s = Stats(comp=comp, sheets_pred=int(comp.max()))
    sizes = np.bincount(comp.ravel())[1:]
    s.largest = float(sizes.max() / max(sizes.sum(), 1)) if sizes.size else 0.0
    if lab is None:
        return s
    gt = lab == 1
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt & known).sum())
    fn = int((~pred & gt).sum())
    s.precision = tp / max(tp + fp, 1)
    s.recall = tp / max(tp + fn, 1)
    if gl is None:
        gl = cc3d.connected_components(gt, connectivity=26)
    s.sheets_true = int(gl.max())
    both = (comp > 0) & (gl > 0)
    if both.any():
        key = comp[both].astype(np.int64) * (int(gl.max()) + 1) + gl[both]
        pairs, n = np.unique(key, return_counts=True)
        pairs = pairs[n >= min_overlap]
        c = pairs // (int(gl.max()) + 1)
        s.merged = int((np.bincount(c) >= 2).sum()) if c.size else 0
    else:
        s.merged = 0
    s.pred_counts = betti_counts(pred, lab)
    return s


# ---------------------------------------------------------------------------------------------------------- layout
_RENDERER = {}
MEASURE_DPI = 200


def text_width_pt(text: str, size: float, weight: str = "normal") -> float:
    """Width in points of one line, measured with the font engine and dpi that draw the figure (hinting changes
    advance widths with the pixel size, so the measurement uses the output dpi)."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.font_manager import FontProperties
    r = _RENDERER.get(MEASURE_DPI)
    if r is None:
        r = _RENDERER[MEASURE_DPI] = RendererAgg(10, 10, MEASURE_DPI)
    w, _, _ = r.get_text_width_height_descent(text, FontProperties(size=size, weight=weight), ismath=False)
    return float(w) * 72.0 / MEASURE_DPI


def wrap(text: str, size: float, max_pt: float, weight: str = "normal") -> list[str]:
    """Greedy wrap that prefers breaks at ' · ' separators, then at spaces; every line fits max_pt."""
    lines = []
    for para in text.split("\n"):
        chunks = para.split(" · ")
        cur = ""
        for ch in chunks:
            trial = ch if not cur else cur + " · " + ch
            if text_width_pt(trial, size, weight) <= max_pt:
                cur = trial
                continue
            if cur:
                lines.append(cur)
                cur = ""
            if text_width_pt(ch, size, weight) <= max_pt:
                cur = ch
                continue
            for word in ch.split(" "):                       # a chunk wider than the line: break at spaces
                trial = word if not cur else cur + " " + word
                if text_width_pt(trial, size, weight) <= max_pt or not cur:
                    cur = trial
                else:
                    lines.append(cur)
                    cur = word
        if cur:
            lines.append(cur)
    return lines


def render_figure(out_png: Path, header: list[tuple[str, float, str]], columns: list[str],
                  rows: list[list[np.ndarray]], row_labels: list[str], dpi: int = 200, tile_px: int | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    global MEASURE_DPI
    MEASURE_DPI = dpi
    ncol, nrow = len(columns), len(rows)
    side = tile_px or max(max(im.shape[:2]) for r in rows for im in r)
    t = side / dpi                                   # one voxel = one pixel at the chosen dpi
    left, right, gap, top, bottom = 0.58, 0.10, 0.05, 0.10, 0.08
    W = left + right + ncol * t + (ncol - 1) * gap
    max_pt = (W - 0.24) * 72 * 0.98
    hdr = [(ln, size, weight) for text, size, weight in header for ln in wrap(text, size, max_pt, weight)]
    hdr_h = sum(1.32 * s / 72 for _, s, _ in hdr)
    col_size = 7.5
    col_lines = [wrap(c, col_size, t * 72 - 2) for c in columns]
    col_h = max(len(c) for c in col_lines) * 1.25 * col_size / 72 + 0.06
    leg_size = 7.0
    leg_h = 0.42
    H = top + hdr_h + 0.10 + col_h + nrow * t + (nrow - 1) * gap + 0.10 + leg_h + bottom
    fig = plt.figure(figsize=(W, H), dpi=dpi, facecolor="white")
    y = H - top
    for ln, size, weight in hdr:
        y -= 1.32 * size / 72
        fig.text(0.12 / W, (y + 0.25 * size / 72) / H, ln, fontsize=size, fontweight=weight, color="#191919",
                 ha="left", va="baseline")
    y -= 0.10 + col_h
    for r, (imgs, rl) in enumerate(zip(rows, row_labels)):
        y0 = y - (r + 1) * t - r * gap
        for c, img in enumerate(imgs):
            ax = fig.add_axes(((left + c * (t + gap)) / W, y0 / H, t / W, t / H))
            ax.imshow(np.clip(img, 0, 1), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
                sp.set_color("#c2c2c2")
            if r == 0:
                ax.set_title("\n".join(col_lines[c]), fontsize=col_size, color="#191919", pad=3)
        lab_lines = []
        for part in rl.split("\n"):
            lab_lines += wrap(part, 6.6, t * 72 - 4)
        fig.text((left - 0.07) / W, (y0 + t / 2) / H, "\n".join(lab_lines), rotation=90, fontsize=6.6,
                 color="#191919", ha="right", va="center", linespacing=1.15)
    handles = [Patch(facecolor=_hex(c), edgecolor="#666666", linewidth=0.3, label=txt) for c, txt in LEGEND]
    ncols = len(handles)
    while True:
        leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, bottom / H), ncol=ncols,
                         frameon=False, fontsize=leg_size, handlelength=1.3, handleheight=0.9, columnspacing=1.0,
                         handletextpad=0.4, borderaxespad=0.0)
        fig.canvas.draw()
        bb = leg.get_window_extent()
        if bb.width <= fig.bbox.width - 8 or ncols <= 1:
            break
        leg.remove()
        ncols = int(np.ceil(ncols / 2)) if ncols > 3 else ncols - 1
    # final check: nothing may leave the canvas. Lines are wrapped with the drawing engine's metrics above; a line
    # that still overflows is shrunk until it fits (and reported), so no run ends with clipped text.
    fig.canvas.draw()
    for txt in fig.texts:
        size0 = txt.get_fontsize()
        for _ in range(12):
            bb = txt.get_window_extent()
            if bb.x0 >= -1 and bb.x1 <= fig.bbox.width + 1 and bb.y0 >= -1 and bb.y1 <= fig.bbox.height + 1:
                break
            txt.set_fontsize(txt.get_fontsize() * 0.96)
            fig.canvas.draw()
        else:
            raise RuntimeError(f"text leaves the figure: {txt.get_text()[:60]!r}")
        if txt.get_fontsize() < size0:
            print(f"{out_png.name}: text shrunk from {size0:.1f} to {txt.get_fontsize():.1f} pt to fit: "
                  f"{txt.get_text()[:60]!r}", file=sys.stderr, flush=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------- headers
def fmt_counts(c) -> str:
    return "/".join(map(str, c)) if c is not None else "-"


def check_parts(guard: Guard) -> list[str]:
    """Check results for a header. Withheld or missing scores are explained in the score line already."""
    parts = [guard.text] if guard.status in ("ok", "unverified") else []
    return parts + ([guard.mask_check] if guard.mask_check else [])


def score_lines(entry: dict | None, guard: Guard, who: str = "") -> list[str]:
    pre = f"{who}: " if who else ""
    if entry is None:
        return [pre + ("official scores withheld: " + guard.text if guard.status in WITHHELD
                       else "official v15: " + guard.text)]
    out = [pre + "official v15 %.4f = 0.30 × TopoScore %.3f + 0.35 × SurfaceDice (τ = 2) %.3f + 0.35 × VOI score %.3f"
           % (entry["composite"], entry["toposcore"], entry["surface_dice"], entry["voi_score"])
           + (" · VOI split %.3f, merge %.3f" % (entry["voi_split"], entry["voi_merge"])
              if "voi_split" in entry and "voi_merge" in entry else "")]
    t = entry.get("topology_by_dimension")
    if t:
        out.append(pre + "TopoScore features matched/predicted/true: " + " · ".join(
            f"{name} {t[k]['matched']}/{t[k]['predicted']}/{t[k]['truth']}" for k, name in COUNT_DIMS if k in t))
    return out


def stats_line(s: Stats, min_overlap: int, who: str = "") -> str:
    pre = f"{who}: " if who else ""
    if s.precision is None:
        return pre + f"drawn mask: {s.sheets_pred} predicted 26-connected sheets (no label)"
    return (pre + f"drawn mask, scored region: voxel precision {s.precision:.3f}, recall {s.recall:.3f}"
            f" · 26-connected sheets predicted {s.sheets_pred} / labelled {s.sheets_true}"
            f" · predicted sheets overlapping 2+ labelled sheets (≥ {min_overlap} voxels each): {s.merged}"
            f" · largest predicted sheet {s.largest:.0%} of predicted voxels")


# ---------------------------------------------------------------------------------------------------------- gallery
CSV_FIELDS = ["id", "scroll_id", "labels", "composite", "toposcore", "surface_dice", "voi_score", "voi_split",
              "voi_merge"] + [f"b{k}_{w}" for k, _ in COUNT_DIMS for w in ("matched", "predicted", "truth")] + [
    "score_source", "label_guard", "mask_check", "precision", "recall", "sheets_predicted", "sheets_labelled",
    "merged_sheets", "slices", "prediction", "png", "compare_name", "compare_composite", "compare_png", "tag",
    "rendered"]


def gallery_row(cid, row, drawn_version, guard: Guard, src_name, s: Stats, slices, source: Source, png, tag,
                cmp_name="", cmp_entry=None, cmp_png=""):
    e = guard.entry or {}
    out = {"id": cid, "scroll_id": row.get("scroll_id", ""), "labels": drawn_version,
           "score_source": src_name if guard.entry else "", "label_guard": f"{guard.status}: {guard.text}"
           + (" - scores withheld" if guard.status in WITHHELD else ""),
           "mask_check": guard.mask_check, "slices": " ".join(f"{AXIS_NAME[x.axis]}{x.index}" for x in slices),
           "prediction": source.describe, "png": png, "compare_name": cmp_name, "compare_png": cmp_png, "tag": tag,
           "rendered": dt.datetime.now().isoformat(timespec="seconds")}
    for k in TERMS + ("voi_split", "voi_merge"):      # full precision: the index rounds the same value as the panel
        out[k] = repr(float(e[k])) if k in e else ""
    t = e.get("topology_by_dimension", {})
    for k, _ in COUNT_DIMS:
        for w in ("matched", "predicted", "truth"):
            out[f"b{k}_{w}"] = t.get(k, {}).get(w, "")
    out["precision"] = f"{s.precision:.4f}" if s.precision is not None else ""
    out["recall"] = f"{s.recall:.4f}" if s.recall is not None else ""
    out["sheets_predicted"] = s.sheets_pred
    out["sheets_labelled"] = s.sheets_true if s.sheets_true is not None else ""
    out["merged_sheets"] = s.merged if s.merged is not None else ""
    out["compare_composite"] = repr(float(cmp_entry["composite"])) if cmp_entry else ""
    return out


def write_gallery(out: Path, new_rows: list[dict]):
    path = out / "volumes.csv"
    rows = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows[r["id"]] = r
    for r in new_rows:
        rows[r["id"]] = r
    def key(r):
        v = _num(r.get("composite"))
        return (v is None, -(v or 0.0), r["id"])
    ordered = sorted(rows.values(), key=key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(ordered)
    scored = [r for r in ordered if _num(r.get("composite")) is not None]
    median_id = scored[(len(scored) - 1) // 2]["id"] if scored else None

    def f3(r, k):
        v = _num(r.get(k))
        return f"{v:.3f}" if v is not None else "-"

    def f4(r, k):
        v = _num(r.get(k))
        return f"{v:.4f}" if v is not None else "-"

    def n(r, k):
        v = r.get(k)
        return "-" if v is None or v == "" else str(v)

    md = ["# Visual review gallery", "",
          f"{len(ordered)} volumes, sorted by official v15 (best first); 'median' marks the median scored volume "
          "(for an even number of scored volumes, the better of the two middle ones). "
          "Precision and recall are per volume, on voxels of the scored region, after post-processing. "
          "TopoScore counts are predicted/true per dimension (components b0, tunnels b1, cavities b2).", "",
          "Legend: " + "; ".join(f"{_hex(c)} {t}" for c, t in LEGEND), "",
          "| rank | volume | scroll | labels | v15 | TopoScore | SurfaceDice | VOI | b0 p/t | b1 p/t | b2 p/t "
          "| precision | recall | panel | comparison |",
          "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for i, r in enumerate(ordered, 1):
        mark = " (median)" if r["id"] == median_id else ""
        cmp = (f"[{r.get('compare_name')}]({r.get('compare_png')})" if r.get("compare_png") else "")
        md.append(f"| {i} | {r['id']}{mark} | {r.get('scroll_id', '')} | {r.get('labels', '')} | {f4(r, 'composite')} "
                  f"| {f3(r, 'toposcore')} | {f3(r, 'surface_dice')} | {f3(r, 'voi_score')} "
                  f"| {n(r, 'b0_predicted')}/{n(r, 'b0_truth')} "
                  f"| {n(r, 'b1_predicted')}/{n(r, 'b1_truth')} "
                  f"| {n(r, 'b2_predicted')}/{n(r, 'b2_truth')} "
                  f"| {f3(r, 'precision')} | {f3(r, 'recall')} | [png]({r.get('png', '')}) | {cmp} |")
    (out / "index.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    legend_html = "".join(f'<span class="sw" style="background:{_hex(c)}"></span>{html.escape(t)}&emsp;'
                          for c, t in LEGEND)
    cards = []
    for i, r in enumerate(ordered, 1):
        thumb = r.get("png", "")
        tpath = out / "thumbs" / (Path(thumb).stem + ".jpg")
        src = f"thumbs/{tpath.name}" if tpath.exists() else thumb
        cmp = (f' · <a href="{html.escape(r["compare_png"])}">vs {html.escape(r.get("compare_name", ""))}</a>'
               if r.get("compare_png") else "")
        med = " <b>(median)</b>" if r["id"] == median_id else ""
        cards.append(
            f'<figure><a href="{html.escape(thumb)}"><img src="{html.escape(src)}" loading="lazy" '
            f'alt="panel {html.escape(r["id"])}"></a><figcaption>#{i} <b>{html.escape(r["id"])}</b>{med} · scroll '
            f'{html.escape(r.get("scroll_id", ""))} · {html.escape(r.get("labels", ""))} labels<br>v15 '
            f'{f4(r, "composite")} · topo {f3(r, "toposcore")} · sdice {f3(r, "surface_dice")} · voi '
            f'{f3(r, "voi_score")}<br>b0 {n(r, "b0_predicted")}/{n(r, "b0_truth")} · b1 '
            f'{n(r, "b1_predicted")}/{n(r, "b1_truth")} · P {f3(r, "precision")} · R '
            f'{f3(r, "recall")}{cmp}</figcaption></figure>')
    page = ("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>Visual review gallery</title>"
            "<style>body{font:14px/1.45 system-ui,'Segoe UI',sans-serif;color:#191919;margin:24px;background:#fff}"
            ".sw{display:inline-block;width:12px;height:12px;margin-right:5px;vertical-align:-1px;"
            "border:1px solid #666}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));"
            "gap:18px}figure{margin:0}img{width:100%;border:1px solid #e7e7e7}figcaption{font-size:12px;"
            "color:#333}</style></head><body><h1>Visual review gallery</h1>"
            f"<p>{len(ordered)} volumes sorted by official v15, best first; '(median)' marks the median scored volume "
            "(for an even number, the better of the two middle ones). Precision and recall: voxels of the "
            "scored region, per volume, after post-processing. b0/b1: TopoScore components and tunnels, "
            f"predicted/true.</p><p>{legend_html}</p><main>{''.join(cards)}</main></body></html>")
    (out / "index.html").write_text(page, encoding="utf-8")
    lines = []
    for r in ordered:
        lines.append(f"{r['id']} scroll {r.get('scroll_id', '')} labels {r.get('labels', '')}: v15 {f4(r, 'composite')} "
                     f"topo {f3(r, 'toposcore')} sdice {f3(r, 'surface_dice')} voi {f3(r, 'voi_score')} | "
                     f"P {f3(r, 'precision')} R {f3(r, 'recall')} sheets {r.get('sheets_predicted', '')}/"
                     f"{r.get('sheets_labelled', '')} | {r.get('label_guard', '')}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def thumbnail(png: Path, out: Path, width: int = 640):
    from PIL import Image
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(png) as im:
        h = int(round(im.height * width / im.width))
        im.convert("RGB").resize((width, h), Image.LANCZOS).save(out, quality=85, optimize=True)


# ---------------------------------------------------------------------------------------------------------- main
def resolve(manifest: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (manifest.parent / q).resolve()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True, help="CSV with id, scroll_id, image, label")
    ap.add_argument("--prob", type=Path, help="directory of <id>.npy probabilities")
    ap.add_argument("--config", type=Path, help="post-processing config (JSON) for --prob")
    ap.add_argument("--masks", type=Path, help="directory of deployed <id>.tif masks (no post-processing)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--tag", default="", help="first words of the header, e.g. the model and checkpoint")
    ap.add_argument("--name", default="", help="short name of the prediction (default: --tag or the source folder)")
    ap.add_argument("--scores", help="'<scoring dir>:<config json>' (tuner cache) or a per-volume CSV")
    ap.add_argument("--scores-labels", default="auto", choices=("auto", "raw", "hole-filled", "closed"),
                    help="label version the scores were computed on (auto: CSV column or path name)")
    ap.add_argument("--labels", default="auto", choices=("auto", "raw", "hole-filled", "closed"),
                    help="label version drawn (auto: from the label path)")
    ap.add_argument("--allow-label-mismatch", action="store_true",
                    help="draw the panel with scores withheld instead of stopping on a label-version mismatch")
    ap.add_argument("--allow-mask-mismatch", action="store_true",
                    help="print scores even when the drawn mask's predicted Betti counts differ from the scored mask")
    ap.add_argument("--no-labels", action="store_true", help="ignore the manifest labels (CT, prediction, sheets)")
    ap.add_argument("--slices", default=None, choices=("interior", "centre", "median", "worst", "fixed"),
                    help="default: interior, or fixed when --fixed is given")
    ap.add_argument("--fixed", default="", help="slices for --slices fixed, e.g. z=160,y=232,x=150")
    ap.add_argument("--margin", type=int, default=12, help="interior slices stay this far inside the scored extent")
    ap.add_argument("--columns", default="ct,label,prediction,error,sheets")
    ap.add_argument("--min-overlap", type=int, default=64,
                    help="voxels a predicted sheet must share with a labelled sheet to count as touching it")
    ap.add_argument("--compare-prob", type=Path)
    ap.add_argument("--compare-config", type=Path, help="default: --config")
    ap.add_argument("--compare-masks", type=Path)
    ap.add_argument("--compare-name", default="reference")
    ap.add_argument("--compare-scores")
    ap.add_argument("--compare-scores-labels", default="auto", choices=("auto", "raw", "hole-filled", "closed"))
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--no-thumbs", action="store_true")
    args = ap.parse_args()
    import cc3d

    if args.slices is None:
        args.slices = "fixed" if args.fixed else "interior"
    elif args.fixed and args.slices != "fixed":
        raise SystemExit(f"--fixed is only used with --slices fixed (got --slices {args.slices})")
    if bool(args.prob) == bool(args.masks):
        raise SystemExit("give exactly one of --prob (with --config) or --masks")
    name = args.name or args.tag or (args.prob or args.masks).name
    src = Source(name, prob=args.prob, cfg_path=args.config, masks=args.masks)
    cmp = None
    if args.compare_prob or args.compare_masks:
        cmp = Source(args.compare_name, prob=args.compare_prob, cfg_path=args.compare_config or args.config,
                     masks=args.compare_masks)
    scores = ScoreSource.load(args.scores, args.scores_labels)
    cmp_scores = ScoreSource.load(args.compare_scores, args.compare_scores_labels)
    columns = [c.strip() for c in args.columns.split(",") if c.strip()]
    bad = [c for c in columns if c not in COLUMN_TITLE]
    if bad:
        raise SystemExit(f"unknown --columns {bad}; choose from {list(COLUMN_TITLE)}")
    fixed = parse_fixed(args.fixed) if args.fixed else []
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    wanted = set(args.ids or [])
    done = []
    for row in rows:
        cid = row["id"]
        if wanted and cid not in wanted:
            continue
        if src.path(cid) is None:
            print(f"{cid}: no prediction in {src.prob or src.masks}; skipped", flush=True)
            continue
        image = resolve(args.manifest, row["image"])
        label_path = None if args.no_labels or not row.get("label") else resolve(args.manifest, row["label"])
        ct = tifffile.imread(image)
        lab = tifffile.imread(label_path) if label_path else None
        drawn_version = "none" if lab is None else (normalise_version(args.labels) if args.labels != "auto"
                                                    else label_version_from_path(label_path))
        truth_c = betti_counts(lab == 1, lab) if lab is not None else None
        if lab is not None:   # label-version guard first: a mismatch stops before any prediction is loaded
            check_scores(scores, cid, drawn_version, truth_c, None, args.allow_label_mismatch)
            if cmp is not None:
                check_scores(cmp_scores, cid, drawn_version, truth_c, None, args.allow_label_mismatch)
        pred = src.load(cid)
        if pred.shape != ct.shape or (lab is not None and lab.shape != ct.shape):
            raise SystemExit(f"{cid}: shapes differ: CT {ct.shape}, label {None if lab is None else lab.shape}, "
                             f"prediction {pred.shape}")
        gl = cc3d.connected_components(lab == 1, connectivity=26) if lab is not None else None
        st = mask_stats(pred, lab, args.min_overlap, gl)
        guard = check_scores(scores, cid, drawn_version, truth_c, st.pred_counts, args.allow_label_mismatch,
                             args.allow_mask_mismatch) if lab is not None else Guard("no scores", "no label")
        pb = sb = gb = None
        if cmp is not None and cmp.path(cid) is not None:      # every check runs before anything is drawn
            pb = cmp.load(cid)
            if pb.shape != ct.shape:
                raise SystemExit(f"{cid}: {cmp.name} prediction shape {pb.shape} differs from CT {ct.shape}")
            sb = mask_stats(pb, lab, args.min_overlap, gl)
            gb = check_scores(cmp_scores, cid, drawn_version, truth_c, sb.pred_counts, args.allow_label_mismatch,
                              args.allow_mask_mismatch) if lab is not None else Guard("no scores", "no label")
        known = (lab != 2) if lab is not None else None
        errors = ((pred ^ (lab == 1)) & known) if lab is not None else None
        slices = choose_slices(args.slices, ct.shape, known, errors, pred, fixed, args.margin)

        cols = [c for c in columns if lab is not None or c not in ("label", "error")]
        grid, labels = [], []
        for sl in slices:
            take = lambda v: None if v is None else np.take(v, sl.index, axis=sl.axis)  # noqa: E731
            g = gray(take(ct))
            grid.append([tile(c, g, take(lab), take(pred), take(st.comp)) for c in cols])
            labels.append(sl.label())
        shape_txt = "x".join(map(str, ct.shape))
        version_txt = {"raw": "raw (as released)", "hole-filled": "hole-filled", "unknown": "version unknown",
                       "none": "none"}[drawn_version]
        head = [(f"{args.tag + ' · ' if args.tag else ''}volume {cid} · scroll {row.get('scroll_id', '?')} · "
                 f"{shape_txt} voxels · labels: {version_txt}", 10.0, "bold")]
        head += [(ln, 8.6, "normal") for ln in score_lines(guard.entry, guard)]
        head.append((stats_line(st, args.min_overlap), 8.0, "normal"))
        checks = check_parts(guard)
        head.append((f"prediction: {src.describe}" + (f" · scores: {scores.name}" if guard.entry else ""), 7.6,
                     "normal"))
        if checks:
            head.append(("checks: " + " · ".join(checks), 7.6, "normal"))
        head.append((f"slices: {args.slices}; image axes: axial = {IMAGE_AXES[0]}, coronal = {IMAGE_AXES[1]}, "
                     f"sagittal = {IMAGE_AXES[2]} (index 0 at top left) · 2-D slices cannot show the per-octant "
                     "components and tunnels that TopoScore counts", 7.0, "normal"))
        titles = []
        for c in cols:
            t = COLUMN_TITLE[c]
            if c == "error":
                t = "error map (prediction vs label)"
            elif c == "sheets" and lab is None:
                t = "predicted sheets (26-connected, one colour each)"
            titles.append(t)
        png = args.out / f"{cid}.png"
        render_figure(png, head, titles, grid, labels, dpi=args.dpi)
        if not args.no_thumbs:
            thumbnail(png, args.out / "thumbs" / (png.stem + ".jpg"))
        line = (f"{cid}: {guard.status}; " + " | ".join(h[0] for h in head[1:4]))
        print(line, flush=True)

        cmp_png, cmp_entry = "", None
        if pb is not None:
            cmp_entry = gb.entry
            ccols = ["ct", "label", "error_a", "error_b", "sheets_a", "sheets_b"] if lab is not None else \
                ["ct", "pred_a", "pred_b", "sheets_a", "sheets_b"]
            cgrid = []
            for sl in slices:
                take = lambda v: None if v is None else np.take(v, sl.index, axis=sl.axis)  # noqa: E731
                g = gray(take(ct))
                lab2, pa, pb2, ca, cb = take(lab), take(pred), take(pb), take(st.comp), take(sb.comp)
                row_tiles = []
                for c in ccols:
                    base, _, which = c.partition("_")
                    p2, c2 = (pa, ca) if which in ("", "a") else (pb2, cb)
                    kind = {"pred": "prediction"}.get(base, base)
                    row_tiles.append(tile(kind, g, lab2, p2, c2))
                cgrid.append(row_tiles)
            ctitles = []
            for c in ccols:
                base, _, which = c.partition("_")
                who = name if which == "a" else cmp.name
                ctitles.append({"ct": "CT", "label": "label", "error": f"error map: {who}",
                                "pred": f"prediction: {who}", "sheets": f"sheets: {who}"}[base])
            chead = [(f"{args.tag + ': ' if args.tag else ''}{name} vs {cmp.name} on identical slices · volume {cid}"
                      f" · scroll {row.get('scroll_id', '?')} · labels: {version_txt}", 10.0, "bold")]
            chead += [(ln, 8.4, "normal") for ln in score_lines(guard.entry, guard, name)]
            chead += [(ln, 8.4, "normal") for ln in score_lines(gb.entry, gb, cmp.name)]
            chead.append((stats_line(st, args.min_overlap, name), 7.8, "normal"))
            chead.append((stats_line(sb, args.min_overlap, cmp.name), 7.8, "normal"))
            chead.append((f"{name}: {src.describe} · {cmp.name}: {cmp.describe}", 7.4, "normal"))
            cchecks = [f"{who}: " + "; ".join(check_parts(g)) for who, g in ((name, guard), (cmp.name, gb))
                       if check_parts(g)]
            if cchecks:
                chead.append(("checks: " + " · ".join(cchecks), 7.4, "normal"))
            chead.append((f"slices chosen on {name} ({args.slices}); same slices for both · image axes as in "
                          f"{cid}.png", 7.0, "normal"))
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", cmp.name)
            cpath = args.out / f"{cid}_vs_{safe}.png"
            render_figure(cpath, chead, ctitles, cgrid, labels, dpi=args.dpi)
            if not args.no_thumbs:
                thumbnail(cpath, args.out / "thumbs" / (cpath.stem + ".jpg"))
            cmp_png = cpath.name
            print(f"{cid}: {cmp.name} comparison written ({gb.status})", flush=True)
        done.append(gallery_row(cid, row, drawn_version, guard, scores.name if scores else "", st, slices, src,
                                png.name, args.tag, cmp.name if cmp_png else "", cmp_entry, cmp_png))
        write_gallery(args.out, done)
    if not done:
        print("nothing rendered", flush=True)


if __name__ == "__main__":
    main()
