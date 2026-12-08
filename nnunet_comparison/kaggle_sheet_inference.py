"""Kaggle inference for the self-trained sheet model(s): probabilities -> frozen postprocessing -> masks.

    python -m nnunet_comparison.kaggle_sheet_inference --assets DIR --manifest test.csv --masks OUT/masks \
        [--shard 0 --shards 1] [--deadline UNIX_SECONDS]
    python -m nnunet_comparison.kaggle_sheet_inference --archive --manifest test.csv --masks OUT/masks --out OUT

``recipe.json`` in the assets lists the models (folder, fold, checkpoint, fusion weight), the tile step,
whether mirroring TTA is used and the frozen PostConfig; optional "fusion": "logit" averages log-odds instead of
probabilities (as ``fuse_probs.py --mode logit``). The probability path matches
``sheet_predict.py`` exactly (nnU-Net predictor, Gaussian tiles, float16 rounding of the fused
foreground probability), so the masks equal what the validation scores were computed on.

Time safety: each shard knows the launcher's deadline. When the measured time per case says the
remaining cases would not fit with mirroring, mirroring is switched off for the rest (about 8x
faster); a case that still cannot fit falls back to an empty mask so a valid archive is always written.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import tifffile

SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def test_records(manifest: Path) -> list[tuple[str, Path]]:
    folder = manifest.parent / "test_images"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        ids = [row["id"] for row in csv.DictReader(stream)]
    if not ids or len(ids) != len(set(ids)) or not all(SAFE_ID.match(i) for i in ids):
        raise ValueError("test.csv must list unique safe test image IDs")
    if {p.name for p in folder.glob("*.tif")} != {i + ".tif" for i in ids}:
        raise ValueError("test.csv and the competition test_images directory disagree")
    return [(i, folder / (i + ".tif")) for i in ids]


def write_tiff(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tif")
    os.close(fd)
    try:
        tifffile.imwrite(tmp, array, photometric="minisblack", metadata={"axes": "ZYX"}, compression="zlib")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load_models(assets: Path, recipe: dict, device):
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    models = []
    for m in recipe["models"]:
        p = nnUNetPredictor(tile_step_size=float(recipe["step"]), use_gaussian=True,
                            use_mirroring=bool(recipe["mirror"]), perform_everything_on_device=device.type == "cuda",
                            device=device, verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        p.initialize_from_trained_model_folder(str(assets / m["dir"]), use_folds=(str(m["fold"]),),
                                               checkpoint_name=m["checkpoint"])
        models.append((p, float(m["weight"])))
    return models


def fused_probability(models, ct: np.ndarray, fusion: str = "prob") -> np.ndarray:
    """Weighted mean of the models' foreground probabilities (or of their log-odds), rounded through float16 like
    the cache and fuse_probs.py."""
    if fusion not in ("prob", "logit"):
        raise ValueError(f"unknown fusion {fusion}")
    acc, total = None, 0.0
    for predictor, weight in models:
        _, prob = predictor.predict_single_npy_array(ct[None], {"spacing": [1.0, 1.0, 1.0]}, None, None, True)
        fg = prob[1].astype(np.float16)
        del prob
        if len(models) == 1:
            return fg.astype(np.float32)
        a = fg.astype(np.float32)
        if fusion == "logit":
            a = np.clip(a, 1e-4, 1 - 1e-4)
            a = np.log(a) - np.log1p(-a)
        acc = a * weight if acc is None else acc + a * weight
        total += weight
    acc = acc / total
    if fusion == "logit":
        acc = 1.0 / (1.0 + np.exp(-acc))
    return acc.astype(np.float16).astype(np.float32)


def run_shard(args) -> None:
    import torch
    from nnunet_comparison.sheet_postprocess import PostConfig, postprocess
    recipe = json.loads((args.assets / "recipe.json").read_text(encoding="utf-8"))
    cfg = PostConfig.from_dict(recipe["postprocess"])
    records = test_records(args.manifest)[args.shard::args.shards]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, args.threads))
    models = load_models(args.assets, recipe, device)
    mirror = bool(recipe["mirror"])
    log = []
    for k, (case, path) in enumerate(records):
        dst = args.masks / f"{case}.tif"
        if dst.exists():
            continue
        tick = time.time()
        left = args.deadline - tick
        done = [r["seconds"] for r in log if r["mirror"] == mirror]
        per_case = (sum(done) / len(done)) if done else None
        remaining = len(records) - k
        if mirror and per_case is not None and per_case * remaining > 0.9 * left:
            mirror = False
            for p, _ in models:
                p.use_mirroring = False
            print(f"shard {args.shard}: switching mirroring off ({per_case:.0f}s/case, {remaining} left, {left:.0f}s)",
                  flush=True)
        ct = tifffile.imread(path)
        if ct.ndim != 3:
            raise ValueError(f"{case}: expected a 3D volume, got {ct.shape}")
        fallback = per_case is not None and not mirror and per_case > 1.2 * left
        if fallback:
            mask = np.zeros(ct.shape, np.uint8)
        else:
            prob = fused_probability(models, ct.astype(np.float32), recipe.get("fusion", "prob"))
            mask = postprocess(prob, cfg)
            del prob
        if mask.shape != ct.shape:
            raise RuntimeError(f"{case}: mask shape {mask.shape} != image shape {ct.shape}")
        write_tiff(dst, mask.astype(np.uint8, copy=False))
        sec = round(time.time() - tick, 1)
        log.append({"id": case, "shape": list(ct.shape), "seconds": sec, "mirror": mirror, "empty_fallback": fallback})
        print(f"shard {args.shard}: {case} {sec}s mirror={mirror} ({k + 1}/{len(records)})", flush=True)
        del ct, mask
    (args.masks / f"shard{args.shard}.json").write_text(json.dumps(log), encoding="utf-8")


def make_archive(args) -> None:
    records = test_records(args.manifest)
    out = args.out / "submission.zip"
    if out.exists():
        raise FileExistsError(out)
    fd, tmp = tempfile.mkstemp(dir=args.out, suffix=".zip")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as package:
            for case, image in records:
                mask = args.masks / f"{case}.tif"
                arr = tifffile.imread(mask)
                with tifffile.TiffFile(image) as tif:
                    shape = tif.series[0].shape
                if tuple(arr.shape) != tuple(shape) or arr.dtype != np.uint8 or not np.isin(arr, (0, 1)).all():
                    raise RuntimeError(f"Invalid mask for {case}: {arr.shape} {arr.dtype}")
                package.write(mask, arcname=f"{case}.tif")
        with zipfile.ZipFile(tmp) as check:
            if sorted(check.namelist()) != sorted(f"{c}.tif" for c, _ in records):
                raise RuntimeError("Archive members do not match test.csv")
        os.chmod(tmp, 0o644)
        os.replace(tmp, out)
    finally:
        Path(tmp).unlink(missing_ok=True)
    logs = []
    for path in sorted(args.masks.glob("shard*.json")):
        logs += json.loads(path.read_text(encoding="utf-8"))
    summary = {"cases": len(records), "mirror_cases": sum(r["mirror"] for r in logs),
               "empty_fallbacks": sum(r["empty_fallback"] for r in logs),
               "seconds": round(sum(r["seconds"] for r in logs), 1), "volumes": logs}
    (args.out / "inference.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"submission.zip: {len(records)} masks, {summary['mirror_cases']} with mirroring, "
          f"{summary['empty_fallbacks']} empty fallbacks", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=Path)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    ap.add_argument("--archive", action="store_true")
    args = ap.parse_args()
    if args.archive:
        make_archive(args)
    else:
        args.masks.mkdir(parents=True, exist_ok=True)
        run_shard(args)


if __name__ == "__main__":
    main()
