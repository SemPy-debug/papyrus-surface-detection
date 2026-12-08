#!/usr/bin/env python3
"""gate_rg.py (5 Dec 2026, report-only): reliability gate on fitted sheets (decision_bar 5 Dec 12:02).

Each component C of the shipped mask (26-connected) owns the fitted voxels whose nearest shipped voxel lies in C. C keeps
its fitted version only if (a) >= KEEP (0.95) of C's voxels outside the 3-voxel face shell (zeroed by the fit, ignored
by the metric) lie within TAU (2) voxels of that fitted version and (b) no voxel that the fitted version adds lies within
TAU voxels of another shipped component; otherwise C reverts to its shipped voxels. Label-free; TAU is the metric's
SurfaceDice tolerance.

    PYTHONPATH=... python gate_rg.py --masks DIR [--fit rg_base] [--base shipped] [--arm rg_gate] [--workers 4]
reads DIR/<base>/<id>.npz and DIR/<fit>/<id>.npz (gen_rg.py layout), writes DIR/<arm>/<id>.npz + .json (seconds, counts).
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

TAU, KEEP, SHELL = 2.0, 0.95, 3


def unpack(p):
    z = np.load(p)
    return np.unpackbits(z["bits"])[: int(np.prod(z["shape"]))].reshape(tuple(z["shape"])).astype(bool)


def gate(base, fit, tau=TAU, keep=KEEP, shell=SHELL):
    base, fit = base.astype(bool), fit.astype(bool)
    lab, n = ndi.label(base, structure=np.ones((3, 3, 3), bool))
    stats = {"components": int(n), "changed": 0, "kept_fit": 0, "reverted_cover": 0, "reverted_contact": 0}
    if n == 0:
        return fit.copy(), stats
    idx = ndi.distance_transform_edt(~base, return_distances=False, return_indices=True)
    owner = lab[idx[0], idx[1], idx[2]]
    del idx
    lab_fit = np.where(fit, owner, 0)
    del owner
    inner = np.zeros(base.shape, bool)
    inner[shell:-shell, shell:-shell, shell:-shell] = True
    ob, of = ndi.find_objects(lab), ndi.find_objects(lab_fit, max_label=n)
    out = fit.copy()
    m = int(np.ceil(tau)) + 1
    for c in range(1, n + 1):
        boxes = [b for b in (ob[c - 1], of[c - 1]) if b is not None]
        lo = [max(0, min(b[k].start for b in boxes) - m) for k in range(3)]
        hi = [min(base.shape[k], max(b[k].stop for b in boxes) + m) for k in range(3)]
        bb = tuple(slice(lo[k], hi[k]) for k in range(3))
        C, F = lab[bb] == c, lab_fit[bb] == c
        if np.array_equal(C, F):
            continue
        stats["changed"] += 1
        Ci = C & inner[bb]
        ok = True
        if not F.any():
            ok, why = False, "reverted_cover"
        else:
            cover = float((ndi.distance_transform_edt(~F)[Ci] <= tau).mean()) if Ci.any() else 1.0
            if cover < keep:
                ok, why = False, "reverted_cover"
            else:
                added = F & ~base[bb]
                others = base[bb] & ~C
                if added.any() and others.any() and bool((ndi.distance_transform_edt(~others)[added] <= tau).any()):
                    ok, why = False, "reverted_contact"
        if ok:
            stats["kept_fit"] += 1
        else:
            stats[why] += 1
            v = out[bb]
            v[F] = False
            v[C] = True
    return out, stats


def job(args):
    cid, d, base_arm, fit_arm, arm = args
    d = Path(d)
    t0 = time.time()
    out, stats = gate(unpack(d / base_arm / f"{cid}.npz"), unpack(d / fit_arm / f"{cid}.npz"))
    dt = time.time() - t0
    (d / arm).mkdir(parents=True, exist_ok=True)
    np.savez(d / arm / f"{cid}.npz", bits=np.packbits(out.ravel()), shape=np.array(out.shape))
    fit_info = json.loads((d / fit_arm / f"{cid}.json").read_text())
    (d / arm / f"{cid}.json").write_text(json.dumps({"seconds": fit_info.get("seconds", 0) + dt, "gate_seconds": dt,
                                                     "fg_frac": float(out.mean()), **stats}))
    return cid, stats, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--base", default="shipped")
    ap.add_argument("--fit", default="rg_base")
    ap.add_argument("--arm", default="rg_gate")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    ids = sorted(p.stem for p in (a.masks / a.fit).glob("*.npz") if (a.masks / a.base / p.name).exists()
                 and not (a.masks / a.arm / p.name).exists())
    print(f"{time.strftime('%H:%M:%S')} gating {len(ids)} volumes ({a.fit} on {a.base} -> {a.arm})", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for cid, s, dt in ex.map(job, [(i, str(a.masks), a.base, a.fit, a.arm) for i in ids]):
            print(f"{time.strftime('%H:%M:%S')} {cid}: {s} {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
