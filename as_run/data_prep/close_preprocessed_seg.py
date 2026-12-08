"""Hole-filled training labels for a fine-tune (7th place: training labels processed like the re-issued test labels).
For every <id>_seg.b2nd of the preprocessed Dataset701 (values -1 outside the crop, 0, 1 surface, 2 ignore): surface =
closing(seg == 1, full 3x3x3, 1 iteration) | (seg == 1), added only on label-0 voxels; -1 and 2 unchanged. Written with
the source's chunks, blocks and compression to OUT/PapyrusPlans_3d_fullres/ (the source folder is not modified).
    python close_preprocessed_seg.py SRC_DIR OUT_DIR WORKERS"""
import sys, os, glob
from multiprocessing import Pool
import numpy as np, blosc2
from scipy import ndimage as ndi
SRC, OUT, NW = sys.argv[1], sys.argv[2], int(sys.argv[3])
def one(p):
    blosc2.set_nthreads(1)
    a = blosc2.open(p, mode="r"); x = a[:]
    s = x[0] == 1
    add = ndi.binary_closing(s, np.ones((3, 3, 3), bool), iterations=1) & (x[0] == 0)
    y = x.copy(); y[0][add] = 1
    o = os.path.join(OUT, os.path.basename(p)); tmp = o + ".part"
    if os.path.exists(tmp): os.remove(tmp)
    blosc2.asarray(np.ascontiguousarray(y), urlpath=tmp, mode="w", chunks=a.chunks, blocks=a.blocks, cparams=a.schunk.cparams)
    os.replace(tmp, o)
    b = blosc2.open(o, mode="r")[:]
    assert b.shape == x.shape and b.dtype == x.dtype and np.array_equal(b[0] == 1, s | add) and np.array_equal(b[0] == 2, x[0] == 2)
    return os.path.basename(p), int(s.sum()), int(add.sum())
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC, "*_seg.b2nd")))
    tot = [0, 0]
    with Pool(NW) as pool:
        for i, (n, s, a) in enumerate(pool.imap_unordered(one, files), 1):
            tot[0] += s; tot[1] += a
            if i % 100 == 0 or i == len(files): print(f"{i}/{len(files)} done; surface voxels +{100 * tot[1] / tot[0]:.2f}% so far", flush=True)
