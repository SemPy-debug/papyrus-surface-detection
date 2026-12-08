#!/usr/bin/env python3
"""gen_rgl.py (5 Dec 2026, report-only): masks for the runner-up LOCAL interpolation arms (rg_local.py), same layout
as gen_rg.py (OUT/<arm>/<id>.npz + .json), scored by score_masks.py.
  rgl_pub   the published local recipe on our probabilities (0.2 base, 0.5/0.6/0.7 alternatives)
  rgl_base  our shipped mask as the base segmentation, then the published local steps
    PYTHONPATH=<repo> <training venv>/bin/python -B gen_rgl.py --prob DIR --manifest M --config CFG --out DIR --workers N
"""
import argparse
import contextlib
import csv
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gen_rg import save

ARMS = ("rgl_base", "rgl_pub")


def job(args):
    cid, prob_path, cfg_dict, out, arms = args
    import rg_local
    from nnunet_comparison.sheet_postprocess import PostConfig, postprocess
    out = Path(out)
    todo = [a for a in arms if not (out / a / f"{cid}.npz").exists()]
    if not todo:
        return cid, "kept"
    prob = np.load(prob_path).astype(np.float32)
    done, sink = [], io.StringIO()
    if "rgl_base" in todo:
        t0 = time.time()
        base = postprocess(prob, PostConfig.from_dict(cfg_dict)).astype(bool)
        t_ship = time.time() - t0
        t0 = time.time()
        with contextlib.redirect_stdout(sink):
            m = rg_local.recipe(prob, base)
        dt = time.time() - t0
        save(out, "rgl_base", cid, m, {"seconds": dt, "shipped_seconds": t_ship})
        done.append(f"rgl_base {dt:.0f}s")
    if "rgl_pub" in todo:
        t0 = time.time()
        with contextlib.redirect_stdout(sink):
            m = rg_local.recipe(prob)
        dt = time.time() - t0
        save(out, "rgl_pub", cid, m, {"seconds": dt})
        done.append(f"rgl_pub {dt:.0f}s")
    return cid, ", ".join(done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    rows = [r for r in csv.DictReader(open(a.manifest)) if r.get("split") == a.split]
    jobs = [(r["id"], str(a.prob / f"{r['id']}.npy"), cfg, str(a.out), a.arms) for r in rows
            if (a.prob / f"{r['id']}.npy").exists()]
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{time.strftime('%H:%M:%S')} {len(jobs)} volumes, arms {a.arms}, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for cid, msg in ex.map(job, jobs):
            print(f"{time.strftime('%H:%M:%S')} {cid}: {msg}", flush=True)


if __name__ == "__main__":
    main()
