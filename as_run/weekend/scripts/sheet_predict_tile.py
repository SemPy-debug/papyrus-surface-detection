"""Full-volume sliding-window inference that saves float16 surface probabilities (scratch copy of
nnunet_comparison/sheet_predict.py with --tile: overrides the trained patch size for inference; 5 Dec 2026, report-only).

    python -m nnunet_comparison.sheet_predict --model RESULTS/Dataset701_Papyrus/TRAINER__PLANS__3d_fullres \
        --manifest data/vm/manifest.csv --split val --out runs/x/prob [--mirror] [--checkpoint checkpoint_best.pth]

Writes <out>/<id>.npy (float16 class-1 probability, ZYX) and <out>/<id>.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import tifffile
import torch


def rows(manifest: Path, split: str, ids=None):
    with open(manifest, newline="") as f:
        for r in csv.DictReader(f):
            if (split == "all" or r.get("split") == split) and (not ids or r["id"] in ids):
                yield r


def resolve(project: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else project / q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--checkpoint", default="checkpoint_best.pth")
    ap.add_argument("--fold", default="0")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pad", type=int, default=0,
                    help="pad every face by this many voxels before inference and crop back (border context)")
    ap.add_argument("--pad-mode", default="reflect", choices=("reflect", "symmetric", "edge", "constant"))
    ap.add_argument("--tile", type=int, default=0, help="inference tile edge (0 = the trained patch size)")
    args = ap.parse_args()

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    project = Path(__file__).resolve().parents[1]
    pred = nnUNetPredictor(tile_step_size=args.step, use_gaussian=True, use_mirroring=args.mirror,
                           perform_everything_on_device=True, device=torch.device(args.device),
                           verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(str(args.model), use_folds=(args.fold,),
                                              checkpoint_name=args.checkpoint)
    trained = list(pred.configuration_manager.patch_size)
    if args.tile > 0:
        pred.configuration_manager.configuration["patch_size"] = [args.tile] * 3
    print(json.dumps({"trained_patch": trained, "inference_patch": list(pred.configuration_manager.patch_size)}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for r in rows(args.manifest, args.split, set(args.ids or [])):
        dst = args.out / f"{r['id']}.npy"
        if dst.exists():
            continue
        img = tifffile.imread(resolve(project, r["image"])).astype(np.float32)
        t0 = time.time()
        if args.pad > 0:
            img = np.pad(img, args.pad, mode=args.pad_mode)
        _, prob = pred.predict_single_npy_array(img[None], {"spacing": [1.0, 1.0, 1.0]}, None, None, True)
        fg = prob[1]
        if args.pad > 0:
            q = args.pad
            fg = fg[q:-q, q:-q, q:-q]
        fg = np.ascontiguousarray(fg).astype(np.float16)
        tmp = dst.with_suffix(".tmp.npy")
        np.save(tmp, fg)
        tmp.replace(dst)
        meta = {"id": r["id"], "shape": list(fg.shape), "model": str(args.model), "checkpoint": args.checkpoint,
                "mirror": args.mirror, "step": args.step, "pad": args.pad, "pad_mode": args.pad_mode, "tile": list(pred.configuration_manager.patch_size), "seconds": round(time.time() - t0, 1)}
        dst.with_suffix(".json").write_text(json.dumps(meta))
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
