#!/usr/bin/env python3
"""Check that a replay of the offline Kaggle notebook reproduces the validation pipeline.

Two independent checks; run either or both:

  --masks M --prob DIR --postprocess CFG
      Rebuild every replayed case's mask from the stored validation probabilities (DIR/<id>.npy) with the shipped
      post-processing (CFG, the JSON passed to stage_private_sheet.py build) and compare the two masks voxel by voxel.
      Independent of the labels. Fresh inference differs from stored float16 probabilities only at voxels lying
      exactly on a threshold, so the masks must agree almost everywhere (Dice >= --min-dice).

  --scores JSON --cache DIR [--cache-config CFG]
      Compare the official per-volume scores of the replayed masks (the JSON written by scrollsurf.evaluate --output)
      with a validation score cache of the same probabilities and post-processing (score_fixed or tune_postprocess
      cache: <id>_<sha1(config)[:16]>.json). The cache must have been scored against the SAME labels as the replay.
      --cache-config picks one configuration in a tuning cache; without it each case needs exactly one cache file.

M is a folder of <id>.tif masks or the notebook's submission.zip. The last line printed is "REPLAY MATCH ..." or
"REPLAY MISMATCH ..."; the exit code is 0 only if every requested check passes.
"""
import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import tifffile


def iter_masks(src: Path):
    if src.is_file() and src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            for name in sorted(n for n in z.namelist() if n.endswith(".tif")):
                yield Path(name).stem, tifffile.imread(io.BytesIO(z.read(name)))
    else:
        paths = sorted(src.glob("*.tif"))
        if not paths:
            raise SystemExit(f"no <id>.tif masks in {src}")
        for p in paths:
            yield p.stem, tifffile.imread(p)


def load_config(path: Path):
    from nnunet_comparison.sheet_postprocess import PostConfig
    return PostConfig(**json.loads(path.read_text()))   # an unknown key raises: code and config must match


def mask_check(args) -> list:
    from nnunet_comparison.sheet_postprocess import postprocess
    cfg = load_config(args.postprocess)
    problems = []
    for cid, got in iter_masks(args.masks):
        src = args.prob / f"{cid}.npy"
        if not src.exists():
            problems.append(f"{cid}: no stored probabilities {src}")
            continue
        ref = np.asarray(postprocess(np.load(src).astype(np.float32), cfg)) > 0
        got = np.asarray(got) > 0
        if got.shape != ref.shape:
            problems.append(f"{cid}: shape {got.shape} != {ref.shape}")
            continue
        diff = int(np.count_nonzero(got ^ ref))
        total = int(got.sum()) + int(ref.sum())
        dice = 2.0 * int(np.count_nonzero(got & ref)) / total if total else 1.0
        ok = dice >= args.min_dice
        print(f"mask {cid}: {diff} of {got.size} voxels differ ({diff / got.size:.2e}); Dice {dice:.6f}; "
              f"foreground replay {int(got.sum())} reference {int(ref.sum())} -> {'ok' if ok else 'DIFFERENT'}")
        if not ok:
            problems.append(f"{cid}: mask Dice {dice:.6f} < {args.min_dice}")
    return problems


def score_check(args) -> list:
    rows = json.loads(args.scores.read_text())["per_volume"]
    key = None
    if args.cache_config:
        key = hashlib.sha1(load_config(args.cache_config).to_json().encode()).hexdigest()[:16]
    problems = []
    for row in rows:
        cid, got = str(row["id"]), float(row["composite"])
        files = [args.cache / f"{cid}_{key}.json"] if key else sorted(args.cache.glob(f"{cid}_*.json"))
        files = [f for f in files if f.exists()]
        if len(files) != 1:
            problems.append(f"{cid}: {len(files)} cache files in {args.cache}"
                            + ("" if key else " (pass --cache-config for a tuning cache)"))
            continue
        ref = float(json.loads(files[0].read_text())["composite"])
        ok = abs(got - ref) <= args.tol
        print(f"score {cid}: replay {got:.6f} validation {ref:.6f} difference {got - ref:+.2e} -> "
              f"{'ok' if ok else 'DIFFERENT'}")
        if not ok:
            problems.append(f"{cid}: score difference {got - ref:+.2e} > {args.tol}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", type=Path, help="replayed masks: folder of <id>.tif or submission.zip")
    ap.add_argument("--prob", type=Path, help="stored validation probabilities (<id>.npy)")
    ap.add_argument("--postprocess", type=Path, help="post-processing JSON shipped in the package")
    ap.add_argument("--min-dice", type=float, default=0.999, help="mask check: smallest Dice between the two masks")
    ap.add_argument("--scores", type=Path, help="scrollsurf.evaluate --output JSON of the replayed masks")
    ap.add_argument("--cache", type=Path, help="validation score cache (same labels as the replay scoring)")
    ap.add_argument("--cache-config", type=Path, help="configuration to select in a tuning cache")
    ap.add_argument("--tol", type=float, default=5e-4, help="score check: largest absolute score difference")
    args = ap.parse_args()
    checks = []
    if args.prob or args.postprocess:
        if not (args.masks and args.prob and args.postprocess):
            ap.error("the mask check needs --masks, --prob and --postprocess")
        checks.append(("masks", mask_check))
    if args.scores or args.cache:
        if not (args.scores and args.cache):
            ap.error("the score check needs --scores and --cache")
        checks.append(("scores", score_check))
    if not checks:
        ap.error("nothing to check: give the mask check and/or the score check arguments")
    problems = []
    for name, fn in checks:
        problems += fn(args)
    names = " + ".join(n for n, _ in checks)
    if problems:
        print(f"REPLAY MISMATCH ({names}): " + "; ".join(problems))
        sys.exit(1)
    print(f"REPLAY MATCH ({names})")


if __name__ == "__main__":
    main()
