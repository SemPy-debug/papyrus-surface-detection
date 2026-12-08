# Shift test of the 4 Dec audit (as_run/audit/shift_all.py), unchanged method, for the frozen packages (5 Dec):
# probability >= 0.5, 8-voxel margin, voxel Dice on label 1 with label 2 excluded, the same nine offsets.
# Usage: python shift_final.py MANIFEST PROB_DIR [PROB_DIR ...]
import csv, sys
import numpy as np, tifffile
man, dirs = sys.argv[1], sys.argv[2:]
cands = [(0,0,0),(-1,-1,-1),(-1,-1,0),(-1,0,-1),(0,-1,-1),(-1,0,0),(0,-1,0),(0,0,-1),(1,1,1)]
for r in csv.DictReader(open(man)):
    cid = r['id']; lab = tifffile.imread(r['label']); c = (slice(8, -8),) * 3
    g = (lab == 1)[c]; k = (lab != 2)[c]
    line = [cid, r['scroll_id']]
    for d in dirs:
        pred = np.asarray(np.load(f'{d}/{cid}.npy', mmap_mode='r') >= 0.5)
        ds = {}
        for sh in cands:
            a = np.roll(pred, sh, axis=(0, 1, 2))[c]
            tp = np.count_nonzero(a & g & k); fp = np.count_nonzero(a & ~g & k); fn = np.count_nonzero(~a & g & k)
            ds[sh] = 2 * tp / max(2 * tp + fp + fn, 1)
        b = max(ds, key=ds.get)
        line.append(f"{d.rstrip('/').split('/')[-1]} D0 {ds[(0,0,0)]:.3f} D(-1,-1,-1) {ds[(-1,-1,-1)]:.3f} D(+1,+1,+1) {ds[(1,1,1)]:.3f} best{b} {ds[b]:.3f}")
    print(' | '.join(line), flush=True)
