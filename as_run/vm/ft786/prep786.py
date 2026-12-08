"""prep786.py — data of the 786-volume fine-tune (package 3, decision_bar 5 Dec 14:43). Adds the 16 volumes of scroll
44430 (9 validation + 7 sealed) to Dataset701 with nnU-Net's own preprocessor and the plans that made the stored cases
(PapyrusPlans.json, 3d_fullres: data identifier PapyrusPlans_3d_fullres). Raw files are linked under ft786/raw with the
names of the original raw dataset (<id>_0000.tif + <id>.json spacing 1,1,1 in imagesTr; <id>.tif + <id>.json in
labelsTr). dataset.json is not changed (numTraining is not read by training).
  python prep786.py verify       re-preprocess stored case 1108059824 (scroll 53997) into a temp folder, compare arrays
                                 and properties with the stored files; exit 1 on any difference
  python prep786.py add CSV      preprocess the volumes of CSV (columns id,image,label) into PapyrusPlans_3d_fullres;
                                 refuses ids that are stored already
  python prep786.py split        append fold 3 = fold 2's 770 training cases + the 16 (786), val = fold 2's val (13,
                                 in-sample; only nnU-Net's end-of-training check uses them); backup splits_final.json.bak_1205"""
import json
import os
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

W = Path("/root/vesuvius-work")
BASE = Path(os.environ["nnUNet_preprocessed"]) / "Dataset701_Papyrus"
OUT = BASE / "PapyrusPlans_3d_fullres"
RAW = W / "ft786/raw"
NEW16 = sorted("2544642863 2626593634 2770853879 3545147380 3931084502 4125736882 489804959 572077733 948300397 "
               "535029841 2517705156 2669341205 3049591468 3060150865 3866421231 4107199299".split())


def link_raw(cid, img, lab):
    files = []
    for sub, src, name in (("imagesTr", img, f"{cid}_0000.tif"), ("labelsTr", lab, f"{cid}.tif")):
        d = RAW / sub
        d.mkdir(parents=True, exist_ok=True)
        dst = d / name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(Path(src).resolve())
        (d / f"{cid}.json").write_text(json.dumps({"spacing": [1, 1, 1]}, indent=2))
        files.append(str(dst))
    return [files[0]], files[1]


def preprocess(cid, img, lab, out_dir):
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    pm = PlansManager(str(BASE / "PapyrusPlans.json"))
    cm = pm.get_configuration("3d_fullres")
    assert cm.data_identifier == "PapyrusPlans_3d_fullres", cm.data_identifier
    dj = json.loads((BASE / "dataset.json").read_text())
    images, seg = link_raw(cid, img, lab)
    DefaultPreprocessor(verbose=False).run_case_save(str(Path(out_dir) / cid), images, seg, pm, cm, dj)


def load_case(d, cid):
    import blosc2
    data = blosc2.open(urlpath=str(Path(d) / f"{cid}.b2nd"), mode="r")
    seg = blosc2.open(urlpath=str(Path(d) / f"{cid}_seg.b2nd"), mode="r")
    props = pickle.load(open(Path(d) / f"{cid}.pkl", "rb"))
    return data[:], seg[:], props, (data.chunks, data.blocks, seg.chunks, seg.blocks)


def same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def verify():
    cid = "1108059824"
    raw = Path("<home>/vesuvius-work/data/val_raw")
    with tempfile.TemporaryDirectory(dir=W / "ft786") as tmp:
        preprocess(cid, raw / f"{cid}_img.tif", raw / f"{cid}_lab.tif", tmp)
        d1, s1, p1, c1 = load_case(OUT, cid)
        d2, s2, p2, c2 = load_case(tmp, cid)
    ok = True
    for name, a, b in (("data", d1, d2), ("seg", s1, s2)):
        eq = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
        diff = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.shape == b.shape else None
        print(f"{name}: shape {a.shape} {b.shape}, dtype {a.dtype} {b.dtype}, identical {eq}, max abs diff {diff}")
        ok &= eq
    for k in sorted(set(p1) | set(p2)):
        e = k in p1 and k in p2 and same(p1[k], p2[k])
        print(f"property {k}: {'same' if e else 'DIFFERENT'}")
        ok &= e
    print("chunks/blocks stored", c1, "new", c2)
    print("VERIFY", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def add(csv_path):
    import csv
    rows = list(csv.DictReader(open(csv_path)))
    for r in rows:
        cid = r["id"]
        assert cid in NEW16, f"{cid} is not one of the 16 scroll-44430 volumes"
        if (OUT / f"{cid}.pkl").exists():
            sys.exit(f"{cid} is stored already: refusing")
    for r in rows:
        preprocess(r["id"], r["image"], r["label"], OUT)
        print("added", r["id"], flush=True)


def split():
    path = BASE / "splits_final.json"
    splits = json.loads(path.read_text())
    assert len(splits) in (3, 4), len(splits)
    f2 = splits[2]
    assert len(f2["train"]) == 770 and len(f2["val"]) == 13
    fold3 = {"train": sorted(set(f2["train"]) | set(NEW16)), "val": sorted(f2["val"])}
    assert len(fold3["train"]) == 786, len(fold3["train"])
    cases = {n[:-4] for n in os.listdir(OUT) if n.endswith(".pkl")}
    missing = set(fold3["train"]) - cases
    assert not missing, f"not preprocessed: {sorted(missing)}"
    assert cases == set(fold3["train"]), f"extra stored cases: {sorted(cases - set(fold3['train']))}"
    if len(splits) == 4:
        assert splits[3] == fold3, "a different fold 3 already exists"
        print("fold 3 already present")
        return
    bak = path.with_name("splits_final.json.bak_1205")
    if not bak.exists():
        shutil.copy2(path, bak)
    new = path.with_name("splits_final.json.new")
    new.write_text(json.dumps(splits + [fold3], indent=4))
    check = json.loads(new.read_text())
    assert check[:3] == splits and check[3] == fold3
    os.replace(new, path)
    print("fold 3 added:", len(fold3["train"]), "train /", len(fold3["val"]), "val")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        verify()
    elif cmd == "add" and len(sys.argv) == 3:
        add(sys.argv[2])
    elif cmd == "split":
        split()
    else:
        sys.exit(__doc__)
