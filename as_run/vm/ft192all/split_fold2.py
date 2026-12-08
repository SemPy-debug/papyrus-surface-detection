"""Add fold 2 to splits_final.json: train on all 770 preprocessed cases (fold 1's train + val), val = fold 1's 13 val
CTs (in-sample; only nnU-Net's own end-of-training check uses them). Folds 0 and 1 stay byte-identical in content.
Idempotent; writes splits_final.json.bak_1204 once and replaces the file atomically."""
import json
import os
import shutil
from pathlib import Path

base = Path(os.environ["nnUNet_preprocessed"]) / "Dataset701_Papyrus"
path = base / "splits_final.json"
splits = json.loads(path.read_text())
f1 = splits[1]
fold2 = {"train": sorted(set(f1["train"]) | set(f1["val"])), "val": sorted(f1["val"])}
cases = {n[:-4] for n in os.listdir(base / "PapyrusPlans_3d_fullres") if n.endswith(".pkl")}
assert set(fold2["train"]) == cases, (len(fold2["train"]), len(cases))
assert len(fold2["train"]) == 770 and len(fold2["val"]) == 13, (len(fold2["train"]), len(fold2["val"]))
if len(splits) == 3:
    assert splits[2] == fold2, "a different fold 2 already exists"
    print("fold 2 already present")
else:
    assert len(splits) == 2, len(splits)
    bak = path.with_name("splits_final.json.bak_1204")
    if not bak.exists():
        shutil.copy2(path, bak)
    new = path.with_name("splits_final.json.new")
    new.write_text(json.dumps(splits + [fold2], indent=4))
    check = json.loads(new.read_text())
    assert check[:2] == splits and check[2] == fold2
    os.replace(new, path)
    print("fold 2 added:", len(fold2["train"]), "train /", len(fold2["val"]), "val")
