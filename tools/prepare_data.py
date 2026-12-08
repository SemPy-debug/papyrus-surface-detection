"""Lay out the competition data for training and evaluation, following configs/splits/split.csv.

    python tools/prepare_data.py [--data DATA_DIR] [--work WORK_DIR] [--raw nnUNet_raw] [--preprocessed nnUNet_preprocessed]

DATA_DIR is the Kaggle competition data (train_images/<id>.tif, train_labels/<id>.tif). Defaults come from the
environment (tools/env.sh: DATA_DIR, WORK_DIR, nnUNet_raw, nnUNet_preprocessed). Writes, with absolute paths:
  WORK_DIR/data/manifest.csv            all 786 CTs: split train (757), val (13 of scroll 53997), test (16 of 44430)
  WORK_DIR/data/val_all/manifest.csv    the 22 validation CTs (13 of scroll 53997, 9 of 44430), split val
  WORK_DIR/data/val_raw/manifest.csv    the 13 CTs of scroll 53997, split val (training monitor)
  WORK_DIR/data/sealed/manifest.csv     the 7 sealed CTs of scroll 44430, split val (kept for one final check)
and the nnU-Net raw dataset nnUNet_raw/Dataset701_Papyrus (the 770 CTs of splits train and val, as symbolic links,
with the 1 mm spacing sidecars that nnU-Net's Tiff3DIO reader expects) plus the plans, dataset files and
splits_final.json in nnUNet_preprocessed/Dataset701_Papyrus (existing files are kept). Then run
    nnUNetv2_preprocess -d 701 -plans_name PapyrusPlans -c 3d_fullres -np 16
once; every configuration in SheetPlans (3d_fullres, 3d_fullres_192, 3d_fullres_256b1) reads that data.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIELDS = ("id", "scroll_id", "split", "image", "label")
NNUNET_FILES = ("PapyrusPlans.json", "SheetPlans.json", "dataset.json", "dataset_fingerprint.json", "splits_final.json")


def env_path(name: str, default: Path | None = None) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else default


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    print(f"{path}: {len(rows)} CTs")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    work = env_path("WORK_DIR", Path.home() / "vesuvius-work")
    ap.add_argument("--data", type=Path, default=env_path("DATA_DIR", work / "data/full-competition"))
    ap.add_argument("--work", type=Path, default=work)
    ap.add_argument("--raw", type=Path, default=env_path("nnUNet_raw", work / "data/raw"))
    ap.add_argument("--preprocessed", type=Path, default=env_path("nnUNet_preprocessed", work / "data/preprocessed"))
    ap.add_argument("--split", type=Path, default=REPO / "configs/splits/split.csv")
    ap.add_argument("--manifests-only", action="store_true", help="write the manifests, not the nnU-Net folders")
    args = ap.parse_args()

    data = args.data.resolve()
    with args.split.open(newline="", encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    rows, missing = [], []
    for r in table:
        image, label = data / "train_images" / f"{r['id']}.tif", data / "train_labels" / f"{r['id']}.tif"
        missing += [str(p) for p in (image, label) if not p.is_file()]
        rows.append({"id": r["id"], "scroll_id": r["scroll_id"], "split": r["split"], "image": str(image),
                     "label": str(label), "role": r["role"]})
    if missing:
        raise SystemExit(f"{len(missing)} files missing under {data}, e.g. {missing[:3]}")

    def pick(roles, split=None):
        return [{**{k: r[k] for k in FIELDS}, **({"split": split} if split else {})} for r in rows if r["role"] in roles]

    out = args.work / "data"
    write_manifest(out / "manifest.csv", pick({"train", "val_53997", "val_44430", "sealed_44430"}))
    write_manifest(out / "val_all/manifest.csv", pick({"val_53997", "val_44430"}, "val"))
    write_manifest(out / "val_raw/manifest.csv", pick({"val_53997"}, "val"))
    write_manifest(out / "sealed/manifest.csv", pick({"sealed_44430"}, "val"))
    if args.manifests_only:
        return

    raw = args.raw / "Dataset701_Papyrus"
    for sub in ("imagesTr", "labelsTr"):
        (raw / sub).mkdir(parents=True, exist_ok=True)
    cases = [r for r in rows if r["split"] in ("train", "val")]
    for r in cases:
        for src, dst, sidecar in ((r["image"], raw / "imagesTr" / f"{r['id']}_0000.tif", raw / "imagesTr" / f"{r['id']}.json"),
                                  (r["label"], raw / "labelsTr" / f"{r['id']}.tif", raw / "labelsTr" / f"{r['id']}.json")):
            if not dst.exists():
                os.symlink(src, dst)
            if not sidecar.exists():
                sidecar.write_text(json.dumps({"spacing": [1.0, 1.0, 1.0]}))
    shutil.copyfile(REPO / "configs/nnunet/dataset.json", raw / "dataset.json")
    print(f"{raw}: {len(cases)} training cases (nnU-Net raw layout)")

    pre = args.preprocessed / "Dataset701_Papyrus"
    pre.mkdir(parents=True, exist_ok=True)
    for name in NNUNET_FILES:
        if not (pre / name).exists():
            shutil.copyfile(REPO / "configs/nnunet" / name, pre / name)
    print(f"{pre}: plans, dataset files and splits_final.json in place")


if __name__ == "__main__":
    main()
