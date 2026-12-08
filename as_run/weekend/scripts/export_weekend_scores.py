#!/usr/bin/env python3
"""export_weekend_scores.py (5 Dec 2026): per-volume official scores of every 5 December arm into one CSV for
as_run/weekend/scores/ (arm, labels, id, scroll, v15, TopoScore, Surface Dice, VOI score)."""
import csv, json, sys
from pathlib import Path
W = Path.home() / "vesuvius-work"; P = W / "post/try-1205"; V = P / "vm"
scroll = {r["id"]: r["scroll_id"] for r in csv.DictReader(open(W / "data/val_all/manifest.csv")) if r["split"] == "val"}
arms = []
def add(name, labels, d, n=22):
    if (d / "cache").is_dir() and len(list((d / "cache").glob("*.json"))) >= n:
        arms.append((name, labels, d))
for lv in ("closed", "minfix"):
    add("shipped (package 2 validation configuration)", lv, P / f"rg_scores_vm_ens_tta/shipped_{lv}")
    for a in ("rg_base", "rg_pub", "rg_union", "rg_gate", "rgl_base", "rgl_pub", "rgl_union"):
        for root in (P / "rg_scores_vm_ens_tta", V / "scores_ens_tta"):
            add(a, lv, root / f"{a}_{lv}")
    for a in ("shell", "octant", "gauss", "logit"):
        add(f"x_{a}", lv, V / "x" / f"x_{a}_ens_tta_{lv}")
    for c in ("0.5_1", "0.5_2", "0.7_1", "0.7_2"):
        add(f"hpeel_{c}", lv, V / "hp" / f"hp_{c}_{lv}")
    for a in ("A", "B", "C"):
        add(f"tile_{a}", lv, V / "tiles" / f"tile_{a}_{lv}")
add("ridge_r1", "closed", P / "ridge_s1_r1"); add("ridge_r15", "closed", P / "ridge_s1_r15")
add("split_0.7", "closed", P / "split07_vm_ens_tta_closed"); add("split_0.8", "closed", P / "split08_vm_ens_tta_closed")
for a, n in (("ridge_r1", "ridge1"), ("ridge_r15", "ridge15"), ("split_0.7", "split07"), ("split_0.8", "split08")):
    add(a, "minfix", V / "rescore" / f"{n}_minfix")
add("package 1 as submitted", "minfix", V / "p1/shipped_minfix")
add("package 1 with arm C's tiles (report-only, scroll 44430)", "minfix", V / "tiles/p1_tile_C_minfix44430", n=9)
seen, rows = set(), []
for name, lv, d in arms:
    if (name, lv) in seen:
        continue
    seen.add((name, lv))
    for f in sorted((d / "cache").glob("*.json")):
        j = json.loads(f.read_text()); cid = f.stem.split("_")[0]
        rows.append([name, lv, cid, scroll[cid], f"{j['composite']:.6f}", f"{j['toposcore']:.6f}", f"{j['surface_dice']:.6f}", f"{j['voi_score']:.6f}"])
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["arm", "labels", "id", "scroll", "v15", "toposcore", "surface_dice", "voi_score"]); w.writerows(rows)
print(f"wrote {len(rows)} rows, {len(seen)} arm/label pairs to {out}")
for name, lv in sorted(seen):
    print(f"  {lv:7s} {name}")
