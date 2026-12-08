# In-sample alignment check (4 Dec): best integer shift of thresholded probabilities against the labels, interior only
# (10-voxel margin), voxel Dice on label==1 with ignore==2 excluded. Run for our EMA ep2800 and for M7 on training-scroll
# volumes both models trained on. Aligned in-sample -> the held-out offset is not an inference/pipeline bug.
import csv, itertools, sys
import numpy as np, tifffile
man, probs = sys.argv[1], sys.argv[2:]
cands = sorted(set(itertools.product((-1, 0, 1), repeat=3)) | {(s * k, 0, 0) for k in (2, 3) for s in (-1, 1)}
               | {(0, s * k, 0) for k in (2, 3) for s in (-1, 1)} | {(0, 0, s * k) for k in (2, 3) for s in (-1, 1)})
for r in csv.DictReader(open(man)):
    lab = tifffile.imread(r["label"]); c = (slice(10, -10),) * 3
    g = (lab == 1)[c]; k = (lab != 2)[c]
    out = [r["id"], r["scroll_id"], f"labelled {g.mean():.4f}"]
    for pdir in probs:
        p = np.asarray(np.load(f"{pdir}/{r['id']}.npy", mmap_mode="r") >= 0.5)
        ds = {}
        for sh in cands:
            a = np.roll(p, sh, axis=(0, 1, 2))[c]
            tp = np.count_nonzero(a & g & k); fp = np.count_nonzero(a & ~g & k); fn = np.count_nonzero(~a & g & k)
            ds[sh] = 2 * tp / max(2 * tp + fp + fn, 1)
        b = max(ds, key=ds.get)
        out.append(f"{pdir.rstrip('/').split('/')[-1]}: D0 {ds[(0, 0, 0)]:.3f} best {b} {ds[b]:.3f}")
    print(" | ".join(out), flush=True)
