#!/usr/bin/env python3
"""gen_rg.py (5 Dec 2026, research follow-up; report-only, nothing ships from here).

Masks for the runner-up global-interpolation test on our own probabilities. Runs in the training venv (numba);
scoring is a separate step in the metric venv (score_masks.py). Arms, per volume:
  shipped  our frozen post-processing (kaggle/post-p1-1205.json), the same-environment baseline
  rg_pub   the runner-up's published recipe (nnunet_comparison.runnerup_global.from_probability, pinned notebook
           300668972) on our probabilities, unchanged: base 0.2/0.83 hysteresis, 0.5 and 0.7 alternatives,
           3D hole fill, face crop, component-wise surface fitting, dust 2000
  rg_base  our shipped mask as the base segmentation, then the published steps after it (face zeroing, dust 1000,
           3D hole fill, crop, component-wise fitting with the published 0.5/0.7 alternatives and parameters, dust 2000)
Masks are saved bit-packed as OUT/<arm>/<id>.npz with OUT/<arm>/<id>.json (seconds); existing files are kept.

    cd <project-drive> && PYTHONPATH=<project-drive> ~/vesuvius-work/venv/bin/python -B gen_rg.py \
        --prob ~/vesuvius-work/prob/vm_ens_tta --manifest ~/vesuvius-work/data/val_closed/manifest.csv \
        --config ~/vesuvius-work/kaggle/post-p1-1205.json --out ~/vesuvius-work/post/try-1205/rg_masks_vm_ens_tta --workers 6
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ARMS = ("shipped", "rg_base", "rg_pub")


def save(out: Path, arm: str, cid: str, m: np.ndarray, info: dict) -> None:
    d = out / arm
    d.mkdir(parents=True, exist_ok=True)
    m = np.asarray(m).astype(bool)
    np.savez(d / f"{cid}.npz", bits=np.packbits(m.ravel()), shape=np.array(m.shape))
    (d / f"{cid}.json").write_text(json.dumps({**info, "fg_frac": float(m.mean())}))


def rg_from_base(prob: np.ndarray, base: np.ndarray) -> np.ndarray:
    """The published recipe after its base segmentation, with `base` in its place (notebook 300668972, cell 1)."""
    import numba
    from scipy.ndimage import binary_fill_holes
    from skimage import morphology
    from threadpoolctl import threadpool_limits
    from nnunet_comparison import runnerup_global as rg
    mod = rg.upstream()
    state, prior = np.random.get_state(), numba.get_num_threads()
    try:
        np.random.seed(rg.SEED)
        numba.set_num_threads(1)
        with threadpool_limits(1):
            pred = mod.zero_volume_faces(np.asarray(base).astype(bool), thickness=3)
            pred = morphology.remove_small_objects(pred, min_size=1000, connectivity=3)
            alts = []
            for t_low in (0.5, 0.7):
                a = mod.topo_postprocess(prob, T_low=t_low, T_high=0.83, z_radius=1, xy_radius=0, dust_min_size=100)
                a = mod.zero_volume_faces(a.astype(bool), thickness=3)
                a = morphology.remove_small_objects(a.astype(bool), min_size=1000, connectivity=3)
                alts.append(a[3:-3, 3:-3, 3:-3])
            pred = binary_fill_holes(pred)[3:-3, 3:-3, 3:-3]
            pred = mod.process_multiple_components_parallel(
                pred, grid_resolution=100, thickness=3, smoothing=1.0, overlap_buffer=0, min_coverage=0.65,
                min_dice=0.7, max_distance=10, alternative_volumes=alts, n_jobs=-1, alt_min_coverage=0.75,
                alt_min_dice=0.45, samples_per_edge=8)
            pred = morphology.remove_small_objects(pred[0], min_size=2000, connectivity=3)
            return np.pad(pred, 3).astype(np.uint8)
    finally:
        np.random.set_state(state)
        numba.set_num_threads(prior)


def job(args):
    cid, prob_path, cfg_dict, out, arms = args
    import contextlib
    import io
    from nnunet_comparison.sheet_postprocess import PostConfig, postprocess
    from nnunet_comparison.runnerup_global import from_probability
    out = Path(out)
    todo = [a for a in arms if not (out / a / f"{cid}.npz").exists()]
    if not todo:
        return cid, "kept"
    prob = np.load(prob_path).astype(np.float32)
    done = []
    t0 = time.time()
    base = postprocess(prob, PostConfig.from_dict(cfg_dict)).astype(bool)
    t_ship = time.time() - t0
    if "shipped" in todo:
        save(out, "shipped", cid, base, {"seconds": t_ship})
        done.append(f"shipped {t_ship:.0f}s")
    sink = io.StringIO()                       # the published code prints a line per component
    if "rg_base" in todo:
        t0 = time.time()
        with contextlib.redirect_stdout(sink):
            m = rg_from_base(prob, base)
        dt = time.time() - t0
        save(out, "rg_base", cid, m, {"seconds": dt, "shipped_seconds": t_ship})
        done.append(f"rg_base {dt:.0f}s")
    if "rg_pub" in todo:
        t0 = time.time()
        with contextlib.redirect_stdout(sink):
            m = from_probability(prob)
        dt = time.time() - t0
        save(out, "rg_pub", cid, m, {"seconds": dt})
        done.append(f"rg_pub {dt:.0f}s")
    return cid, ", ".join(done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    rows = [r for r in csv.DictReader(open(a.manifest)) if r.get("split") == a.split and (not a.ids or r["id"] in a.ids)]
    jobs = [(r["id"], str(a.prob / f"{r['id']}.npy"), cfg, str(a.out), a.arms) for r in rows
            if (a.prob / f"{r['id']}.npy").exists()]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "arms.json").write_text(json.dumps({"config": cfg, "arms": a.arms, "prob": str(a.prob)}, indent=1))
    print(f"{time.strftime('%H:%M:%S')} {len(jobs)} volumes, arms {a.arms}, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for cid, msg in ex.map(job, jobs):
            print(f"{time.strftime('%H:%M:%S')} {cid}: {msg}", flush=True)


if __name__ == "__main__":
    main()
