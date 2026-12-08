#!/usr/bin/env python3
"""try_extra3.py (5 Dec 2026, research follow-up; report-only, nothing ships from here): try_extra2.py plus the
homotopic peel hpeel (decision_bar 5 Dec 12:32), and --check (topology unit check of hpeel, no scoring).

Shipped post-processing, then ONE experimental operation, scored with the official v15 scorer. Results are cached per
volume in OUT/cache/<id>_<key>.json, key = sha1(config + extra)[:16], so a rerun resumes. The frozen pipeline and its
configuration keys are untouched: this file only imports nnunet_comparison.

    cd <project-drive> && flock ~/vesuvius-work/logs/score.lock env PYTHONPATH=<project-drive> \
        work/metric/venv/bin/python -B ~/vesuvius-work/scratch/try-1205/try_extra.py --prob DIR --manifest M \
        --config cfg.json --extra '{"op": "ridge", "sigma": 1.0, "r": 1.0}' --out DIR --ref REF_DIR --workers 4

Operations (--extra JSON, "op" plus parameters):
  identity                      nothing (harness check: must reproduce the shipped cache)
  ridge  sigma r tie post_lut dust_after
                                keep mask voxels where the Gaussian-smoothed probability is a maximum along the
                                local sheet normal (eigenvector of the most negative Hessian eigenvalue, sigma), then
                                dilate those ridge voxels with a ball of radius r, intersect with the mask, re-apply
                                the plug table and the final dust removal (defaults: sigma 1.0, r 1.0, both on)
  hpeel  tau layers post_lut dust_after
                                per layer: boundary voxels of the mask at the start of the layer (6-neighbour background)
                                with p < tau, not within 1 voxel of the volume border or of the scorer's octant cuts, in
                                the 8 parity subfields, removed only if simple under both (6,26) and (26,6)
                                (simple_lut_626_266.npy, SHA-256 checked); then the plug table and the final dust removal
  peel   t iters post_lut dust_after
                                remove boundary voxels (6-connected boundary of the mask) whose probability is below
                                t, iters times
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

PROJECT = Path("<project-drive>")


def ball(r: float) -> np.ndarray:
    k = int(np.floor(r))
    g = np.mgrid[-k:k + 1, -k:k + 1, -k:k + 1]
    return (g ** 2).sum(0) <= r * r + 1e-6


def _finish(out: np.ndarray, post_lut: bool, dust_after: int) -> np.ndarray:
    from nnunet_comparison.sheet_postprocess import dust
    if post_lut:
        from nnunet_comparison.plug_lut import lut_plug
        out = lut_plug(out.astype(np.uint8)).astype(bool)
    if dust_after:
        out = dust(out.astype(np.uint8), int(dust_after)).astype(bool)
    return out


def op_identity(mask, prob):
    return mask.astype(bool)


def op_ridge(mask, prob, sigma=1.0, r=1.0, tie=True, post_lut=True, dust_after=2000):
    m = mask.astype(bool)
    if not m.any():
        return m
    idx = np.nonzero(m)
    pf = prob.astype(np.float32)
    p = ndi.gaussian_filter(pf, sigma)
    h = np.empty((idx[0].size, 3, 3), np.float32)
    for a in range(3):
        for b in range(a, 3):
            order = [0, 0, 0]
            order[a] += 1
            order[b] += 1
            d = ndi.gaussian_filter(pf, sigma, order=order)
            h[:, a, b] = d[idx]
            h[:, b, a] = h[:, a, b]
            del d
    _, v = np.linalg.eigh(h)
    n = v[:, :, 0]                      # across the sheet: eigenvector of the most negative eigenvalue
    c = np.stack(idx).astype(np.float32)
    plus = ndi.map_coordinates(p, c + n.T, order=1, mode="nearest")
    minus = ndi.map_coordinates(p, c - n.T, order=1, mode="nearest")
    ctr = p[idx]
    keep = (ctr >= plus) & ((ctr >= minus) if tie else (ctr > minus))
    rid = np.zeros_like(m)
    rid[idx] = keep
    out = ndi.binary_dilation(rid, structure=ball(r)) & m
    return _finish(out, post_lut, dust_after)


def op_peel(mask, prob, t=0.5, iters=1, post_lut=True, dust_after=2000):
    m = mask.astype(bool)
    for _ in range(int(iters)):
        boundary = m & ~ndi.binary_erosion(m, structure=ndi.generate_binary_structure(3, 1))
        m = m & ~(boundary & (prob < t))
    return _finish(m, post_lut, dust_after)


LUT_FILE = Path(__file__).resolve().with_name("simple_lut_626_266.npy")
LUT_SHA = "842c2667a236236082a53959ff48f43f215166ace15a0eefd3a55dcc12184ec9"
OFFS26 = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dy, dx) != (0, 0, 0)]
_LUT = []


def simple_lut() -> np.ndarray:
    if not _LUT:
        data = LUT_FILE.read_bytes()
        if hashlib.sha256(data).hexdigest() != LUT_SHA:
            raise ValueError(f"{LUT_FILE} has an unexpected SHA-256")
        _LUT.append(np.load(LUT_FILE))
    return _LUT[0]


def hpeel(mask, prob, tau=0.5, layers=1):
    """Homotopic peel; returns (mask, removed voxels). See the module docstring."""
    m = mask.astype(bool).copy()
    lut = simple_lut()
    allowed = np.zeros(m.shape, bool)
    allowed[1:-1, 1:-1, 1:-1] = True
    for ax, n in enumerate(m.shape):
        c = n // 2 + n % 2
        sl = [slice(None)] * 3
        sl[ax] = slice(max(c - 1, 0), c + 1)
        allowed[tuple(sl)] = False
    low = prob < tau
    st6 = ndi.generate_binary_structure(3, 1)
    removed = 0
    for _ in range(int(layers)):
        border = m & ~ndi.binary_erosion(m, structure=st6, border_value=1)
        z, y, x = np.nonzero(border & low & allowed)
        if z.size == 0:
            break
        par = (z & 1) * 4 + (y & 1) * 2 + (x & 1)
        for s in range(8):
            sel = par == s
            if not sel.any():
                continue
            zs, ys, xs = z[sel], y[sel], x[sel]
            code = np.zeros(zs.size, np.int64)
            for j, (dz, dy, dx) in enumerate(OFFS26):
                code |= m[zs + dz, ys + dy, xs + dx].astype(np.int64) << j
            ok = ((lut[code >> 3] >> (code & 7)) & 1).astype(bool)
            m[zs[ok], ys[ok], xs[ok]] = False
            removed += int(ok.sum())
    return m, removed


def op_hpeel(mask, prob, tau=0.5, layers=1, post_lut=True, dust_after=2000):
    m, _ = hpeel(mask, prob, tau, layers)
    return _finish(m, post_lut, dust_after)


def op_shell(mask, prob, t=3, dust_after=2000):
    """2nd place: blank the 3-voxel face shell (label 2 in the hidden test), then remove dust again, so the scorer's own
    blanking leaves no fragments."""
    from nnunet_comparison.sheet_postprocess import dust
    m = mask.astype(bool).copy()
    m[:t] = m[-t:] = False
    m[:, :t] = m[:, -t:] = False
    m[:, :, :t] = m[:, :, -t:] = False
    return dust(m.astype(np.uint8), int(dust_after)).astype(bool) if dust_after else m


def op_octant(mask, prob, n=10, conn=26):
    """9th place: remove components of fewer than n voxels inside each of the scorer's 2x2x2 TopoScore tiles (cuts at
    n//2 along each axis, as topometrics.leaderboard._octant_slices)."""
    m = mask.astype(bool).copy()
    st = np.ones((3, 3, 3), bool) if conn == 26 else ndi.generate_binary_structure(3, 1)
    cuts = [[(0, s // 2 + s % 2), (s // 2 + s % 2, s)] for s in m.shape]
    for z0, z1 in cuts[0]:
        for y0, y1 in cuts[1]:
            for x0, x1 in cuts[2]:
                v = m[z0:z1, y0:y1, x0:x1]
                lab, k = ndi.label(v, structure=st)
                if k:
                    size = np.bincount(lab.ravel())
                    small = np.nonzero(size < n)[0]
                    small = small[small > 0]
                    if small.size:
                        v[np.isin(lab, small)] = False
    return m


def op_gauss(mask, prob, sigma=1.0, thr=0.5, post_lut=True, dust_after=2000):
    """9th place: Gaussian-smooth the binary mask (sigma 1) and re-threshold at 0.5; then the plug table and dust."""
    out = ndi.gaussian_filter(mask.astype(np.float32), sigma) >= thr
    return _finish(out, post_lut, dust_after)


OPS = {"hpeel": op_hpeel, "identity": op_identity, "ridge": op_ridge, "peel": op_peel, "shell": op_shell, "octant": op_octant,
       "gauss": op_gauss}


def _label_path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJECT / q


def _job(args):
    cid, prob_path, label_path, cfg_dict, extra = args
    from nnunet_comparison.sheet_postprocess import PostConfig, postprocess
    from scrollsurf.evaluate import score_volume
    cfg = PostConfig.from_dict(cfg_dict)
    prob = np.load(prob_path).astype(np.float32)
    truth = tifffile.imread(label_path)
    m = postprocess(prob, cfg)
    params = {k: v for k, v in extra.items() if k != "op"}
    m = OPS[extra["op"]](m, prob, **params)
    s = score_volume(m.astype(truth.dtype), truth)
    s["fg_frac"] = float(np.mean(m))
    return cid, s


def check_hpeel(a, cfg, extra):
    """Before any score: the untruncated mask's tile-summed Betti numbers and 26-component count are unchanged."""
    import time
    import cc3d
    from nnunet_comparison.sheet_postprocess import PostConfig, postprocess
    from nnunet_comparison.topo_proxy import betti_tiles
    pc = PostConfig.from_dict(cfg)
    for cid in a.ids:
        prob = np.load(a.prob / f"{cid}.npy").astype(np.float32)
        m = postprocess(prob, pc).astype(bool)
        t0 = time.time()
        m2, removed = hpeel(m, prob, extra.get("tau", 0.5), extra.get("layers", 1))
        dt = time.time() - t0
        b, b2 = betti_tiles(m), betti_tiles(m2)
        c, c2 = (int(cc3d.connected_components(v, connectivity=26, return_N=True)[1]) for v in (m, m2))
        ok = bool(np.array_equal(b, b2) and c == c2 and not (m2 & ~m).any())
        print(f"{cid}: removed {removed} of {int(m.sum())} ({100 * removed / max(int(m.sum()), 1):.1f}%) in {dt:.1f} s; "
              f"tile Betti {b.tolist()} -> {b2.tolist()}; 26-components {c} -> {c2}; {'TOPOLOGY OK' if ok else 'TOPOLOGY CHANGED'}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--extra", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref", type=Path, help="score cache folder of the shipped config (one record per volume)")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="hpeel topology unit check on --ids, no scoring")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    extra = json.loads(a.extra)
    if a.check:
        return check_hpeel(a, cfg, extra)
    assert extra.get("op") in OPS, f"unknown op {extra.get('op')}"
    key = hashlib.sha1((json.dumps(cfg, sort_keys=True) + json.dumps(extra, sort_keys=True)).encode()).hexdigest()[:16]
    rows = [r for r in csv.DictReader(open(a.manifest)) if r.get("split") == a.split and (not a.ids or r["id"] in a.ids)]
    scroll = {r["id"]: r.get("scroll_id", "?") for r in rows}
    cache = a.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    (a.out / "extra.json").write_text(json.dumps({"config": cfg, "extra": extra, "key": key}, indent=1))
    res, todo = {}, []
    for r in rows:
        f = cache / f"{r['id']}_{key}.json"
        if f.exists():
            res[r["id"]] = json.loads(f.read_text())
        elif (a.prob / f"{r['id']}.npy").exists():
            todo.append((r["id"], str(a.prob / f"{r['id']}.npy"), str(_label_path(r["label"])), cfg, extra))
    if todo:
        with ProcessPoolExecutor(a.workers) as ex:
            for cid, s in ex.map(_job, todo):
                res[cid] = s
                (cache / f"{cid}_{key}.json").write_text(json.dumps(s))
    ids = sorted(res)
    mean = lambda k, sel: float(np.mean([res[i][k] for i in sel])) if sel else float("nan")
    by = {sc: [i for i in ids if scroll[i] == sc] for sc in sorted(set(scroll.values()))}
    line = (f"{extra} n={len(ids)} v15 {mean('composite', ids):.4f} topo {mean('toposcore', ids):.3f} "
            f"sdice {mean('surface_dice', ids):.3f} voi {mean('voi_score', ids):.3f} fg {mean('fg_frac', ids):.4f} | "
            + " ".join(f"{sc} {mean('composite', sel):.4f}" for sc, sel in by.items()))
    if a.ref:
        ref = {}
        for f in glob.glob(str(a.ref / "cache" / "*.json")):
            ref.setdefault(os.path.basename(f).split("_")[0], []).append(json.load(open(f)))
        pair = [i for i in ids if len(ref.get(i, [])) == 1]
        d = {i: res[i]["composite"] - ref[i][0]["composite"] for i in pair}
        terms = {k: float(np.mean([res[i][k] - ref[i][0][k] for i in pair])) for k in ("toposcore", "surface_dice", "voi_score")}
        line += (f" | PAIRED vs ref on {len(pair)}: {np.mean(list(d.values())):+.4f}, better {sum(v > 0 for v in d.values())}"
                 f"/worse {sum(v < 0 for v in d.values())}; topo {terms['toposcore']:+.3f} sdice {terms['surface_dice']:+.3f}"
                 f" voi {terms['voi_score']:+.3f}; per scroll "
                 + " ".join(f"{sc} {np.mean([d[i] for i in sel if i in d]):+.4f}" for sc, sel in by.items() if any(i in d for i in sel)))
    print(line, flush=True)


if __name__ == "__main__":
    main()
