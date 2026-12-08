"""Voxel precision / recall / Dice of cached probabilities against labels (ignore label 2 excluded).

    python -m nnunet_comparison.voxel_pr --prob runs/x/prob --manifest data/vm/manifest.csv [--split val] \
        [--thresholds 0.3 0.5 0.7]

A quick training-trend check that needs no topology scoring: it shows over- or under-prediction
that a single pseudo-Dice number hides.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile


def counts(prob: np.ndarray, label: np.ndarray, thr: float) -> tuple[int, int, int]:
    known = label != 2
    pred = (prob >= thr) & known
    truth = label == 1
    tp = int((pred & truth).sum())
    return tp, int(pred.sum()) - tp, int(truth.sum()) - tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5])
    args = ap.parse_args()
    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") == args.split and (args.prob / f"{r['id']}.npy").exists()]
    if not rows:
        raise SystemExit("no cached probabilities")
    total = {t: np.zeros(3, np.int64) for t in args.thresholds}
    per_case = []
    for r in rows:
        prob = np.load(args.prob / f"{r['id']}.npy").astype(np.float32)
        label = tifffile.imread(r["label"])
        entry = {"id": r["id"]}
        for t in args.thresholds:
            c = np.array(counts(prob, label, t))
            total[t] += c
            tp, fp, fn = c
            entry[f"dice@{t}"] = round(2 * tp / max(1, 2 * tp + fp + fn), 4)
        per_case.append(entry)
    summary = {}
    for t, (tp, fp, fn) in total.items():
        summary[str(t)] = {"precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / max(1, tp + fn), 4),
                           "dice": round(2 * tp / max(1, 2 * tp + fp + fn), 4)}
    print(json.dumps({"n_cases": len(rows), "pooled": summary, "per_case": per_case}))


if __name__ == "__main__":
    main()
