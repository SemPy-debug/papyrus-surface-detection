#!/usr/bin/env python3
"""score_masks.py (5 Dec 2026, research follow-up; report-only): official v15 for bit-packed masks of gen_rg.py.

For each arm folder MASKS/<arm>/<id>.npz, scores the mask against the manifest's labels with scrollsurf.evaluate's
score_volume (the official scorer) and writes OUT/<arm>_<labels>/cache/<id>_<key>.json, one record per volume
(score_fixed's layout, so nnunet_comparison.compare_dirs pairs it with any score cache). Existing records are kept.

    cd <project-drive> && PYTHONPATH=<project-drive> work/metric/venv/bin/python -B score_masks.py \
        --masks DIR --manifest ~/vesuvius-work/data/val_closed/manifest.csv --labels closed --out DIR --workers 5
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

PROJECT = Path("<project-drive>")


def job(args):
    arm, cid, npz, label, rec = args
    from scrollsurf.evaluate import score_volume
    z = np.load(npz)
    m = np.unpackbits(z["bits"])[: int(np.prod(z["shape"]))].reshape(tuple(z["shape"])).astype(np.uint8)
    truth = tifffile.imread(label)
    s = score_volume(m.astype(truth.dtype), truth)
    info = json.loads(Path(npz).with_suffix(".json").read_text())
    s.update({k: v for k, v in info.items() if k in ("seconds", "shipped_seconds", "fg_frac")})
    Path(rec).parent.mkdir(parents=True, exist_ok=True)
    Path(rec).write_text(json.dumps(s))
    return arm, cid, s["composite"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--labels", required=True, help="label version tag for the output folder name (closed or raw)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.manifest)) if r.get("split") == a.split]
    arms = a.arms or sorted(p.name for p in a.masks.iterdir() if p.is_dir())
    jobs = []
    for arm in arms:
        key = hashlib.sha1(f"{a.masks.resolve()}|{arm}|{a.labels}".encode()).hexdigest()[:16]
        for r in rows:
            npz = a.masks / arm / f"{r['id']}.npz"
            lab = Path(r["label"]) if Path(r["label"]).is_absolute() else PROJECT / r["label"]
            rec = a.out / f"{arm}_{a.labels}" / "cache" / f"{r['id']}_{key}.json"
            if npz.exists() and not rec.exists():
                jobs.append((arm, r["id"], str(npz), str(lab), str(rec)))
    print(f"{time.strftime('%H:%M:%S')} scoring {len(jobs)} masks ({a.labels} labels), {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for arm, cid, v in ex.map(job, jobs):
            print(f"{time.strftime('%H:%M:%S')} {arm} {cid}: v15 {v:.4f}", flush=True)


if __name__ == "__main__":
    main()
