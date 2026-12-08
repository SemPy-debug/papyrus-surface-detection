"""Nine-offset alignment audit (as shift_all.py) for several probability folders; summary per model and scroll.
Usage: python shift_models.py MODEL [MODEL ...]   (folders under ~/vesuvius-work/prob; labels from data/val_all)."""
import csv, os, sys
import numpy as np, tifffile
H = os.path.expanduser('~/vesuvius-work')
rows = list(csv.DictReader(open(f'{H}/data/val_all/manifest.csv')))
cands = [(0,0,0),(-1,-1,-1),(-1,-1,0),(-1,0,-1),(0,-1,-1),(-1,0,0),(0,-1,0),(0,0,-1),(1,1,1)]
models = sys.argv[1:]
res = {m: [] for m in models}
for r in rows:
    cid = r['id']; lab = tifffile.imread(r['label']); c = (slice(8, -8),) * 3
    g = (lab == 1)[c]; k = (lab != 2)[c]
    for m in models:
        pred = np.asarray(np.load(f'{H}/prob/{m}/{cid}.npy', mmap_mode='r') >= 0.5)
        ds = {}
        for sh in cands:
            a = np.roll(pred, sh, axis=(0, 1, 2))[c]
            tp = np.count_nonzero(a & g & k); fp = np.count_nonzero(a & ~g & k); fn = np.count_nonzero(~a & g & k)
            ds[sh] = 2 * tp / max(2 * tp + fp + fn, 1)
        b = max(ds, key=ds.get)
        res[m].append((r['scroll_id'], cid, ds[(0, 0, 0)], b, ds[b]))
        print(f"{cid} {r['scroll_id']} {m} D0 {ds[(0,0,0)]:.3f} best{b} {ds[b]:.3f}", flush=True)
print("# summary per model and scroll: volumes with best offset (+1,+1,+1) / zero, distinct best offsets, mean D0 -> mean best")
for m in models:
    for s in ('44430', '53997'):
        v = [x for x in res[m] if x[0] == s]
        if not v:
            continue
        n111 = sum(x[3] == (1, 1, 1) for x in v); n0 = sum(x[3] == (0, 0, 0) for x in v)
        d0 = sum(x[2] for x in v) / len(v); db = sum(x[4] for x in v) / len(v)
        print(f"# {m} scroll {s}: {len(v)} volumes; best (+1,+1,+1) on {n111}, zero on {n0}; "
              f"{len({x[3] for x in v})} distinct best offsets; mean voxel Dice {d0:.3f} -> {db:.3f} (gain {db - d0:+.3f})")
