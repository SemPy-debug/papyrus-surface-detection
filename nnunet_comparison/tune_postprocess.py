"""Select postprocessing with the official v15 scorer on cached validation probabilities.

Run inside the metric environment (work/metric/venv):

    work/metric/venv/bin/python -m nnunet_comparison.tune_postprocess \
        --prob runs/x/prob --manifest data/vm/manifest.csv --split val --out runs/x/postprocess [--grid quick|full]

Stage 1 tunes threshold/hysteresis/dust; stage 2 toggles the topology steps on the
stage-1 winner one at a time (greedy forward selection). A step is kept only if it raises
the mean composite score. Writes results.csv, best.json (frozen PostConfig) and report.json.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import tifffile

from nnunet_comparison.sheet_postprocess import PostConfig, postprocess

PROJECT = Path(__file__).resolve().parents[1]


def _label_path(row):
    p = Path(row["label"])
    return p if p.is_absolute() else PROJECT / p


def _score_case(job):
    case_id, prob_path, label_path, cfg_dict = job
    from scrollsurf.evaluate import score_volume
    cfg = PostConfig.from_dict(cfg_dict)
    prob = np.load(prob_path).astype(np.float32)
    truth = tifffile.imread(label_path)
    pred = postprocess(prob, cfg).astype(truth.dtype)
    s = score_volume(pred, truth)
    return case_id, cfg.to_json(), s


CACHE: Path | None = None


def _cache_file(cid, key):
    import hashlib
    return CACHE / f"{cid}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"


def evaluate(cfgs, cases, workers, retries=3):
    """Score every (config, case); results are cached on disk so a crashed run resumes."""
    from concurrent.futures.process import BrokenProcessPool
    out, todo = {}, []
    for c in cfgs:
        for cid, pp, lp in cases:
            f = _cache_file(cid, c.to_json())
            if f.exists():
                out.setdefault(c.to_json(), {})[cid] = json.loads(f.read_text())
            else:
                todo.append((cid, pp, lp, asdict(c)))
    for attempt in range(retries):
        if not todo:
            break
        try:
            with ProcessPoolExecutor(workers) as ex:
                for cid, key, s in ex.map(_score_case, todo):
                    out.setdefault(key, {})[cid] = s
                    _cache_file(cid, key).write_text(json.dumps(s))
            todo = []
        except BrokenProcessPool:
            todo = [j for j in todo if not _cache_file(j[0], PostConfig.from_dict(j[3]).to_json()).exists()]
            workers = max(1, workers - 1)
            print(f"worker pool broke (memory?); retrying {len(todo)} jobs with {workers} workers", flush=True)
    if todo:
        raise RuntimeError(f"{len(todo)} scoring jobs failed after {retries} attempts")
    return out


def summarise(res):
    rows = []
    for key, per in res.items():
        comp = [v["composite"] for v in per.values()]
        rows.append({"config": key, "mean": float(np.mean(comp)), "min": float(np.min(comp)),
                     "topo": float(np.mean([v["toposcore"] for v in per.values()])),
                     "sdice": float(np.mean([v["surface_dice"] for v in per.values()])),
                     "voi": float(np.mean([v["voi_score"] for v in per.values()])), "n": len(comp)})
    return sorted(rows, key=lambda r: -r["mean"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grid", choices=("fast", "quick", "full", "v2", "v3", "v4", "v5", "v6"), default="quick")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 3))
    ap.add_argument("--min-gain", type=float, default=0.001, help="robust grids: smallest accepted mean gain")
    args = ap.parse_args()

    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") == args.split]
    cases = [(r["id"], str(args.prob / f"{r['id']}.npy"), str(_label_path(r)))
             for r in rows if (args.prob / f"{r['id']}.npy").exists()]
    if not cases:
        raise SystemExit("No cached probabilities found")
    args.out.mkdir(parents=True, exist_ok=True)
    global CACHE
    CACHE = args.out / "cache"
    CACHE.mkdir(exist_ok=True)

    if args.grid == "v4":     # own model (22 volumes): starts at the M7 choice (x15); our noisier outputs gained from
        # x25 on epoch 300 (+0.009, 3 of 4 volumes) and lost with the bridge cut (merges turned into splits), so this
        # grid tests stronger and topology-guided smoothing, a higher low threshold, guarded closing and plane filling.
        stage1 = [PostConfig(t_high=0.5, t_low=0.3, min_size=2000, median_iter=15, plug6=False, lut_plug=True,
                             dust_after=2000)]
        steps = [dict(median_iter=m) for m in (20, 25, 30, 40)] + [dict(t_low=0.4), dict(median_k=13), dict(median_k=15),
                 dict(topo_levels=(25, 40)), dict(close_r=3.25, close_guard=True), dict(plane_fill=True)]
        return run_stages(args, cases, stage1, steps, robust=True, min_gain=args.min_gain)
    if args.grid == "v5":     # final tuning of our own model: grid v3 plus late dust removal at 8k / 20k voxels.
        # Own EMA ep1200 on 22 volumes (3 Dec): final dust 20k +0.0049 (8 better / 3 worse; on one volume the mid-size
        # fragments vanish, components 117 -> 14, topo 0.11 -> 0.47), 8k +0.0001; guarded closing 0.0000 and plane
        # fill -0.0003 (left out). 1st place (private LB): dropping components below 20k voxels was their largest
        # post-processing gain. The robust rule decides on the final model's own outputs.
        stage1 = [PostConfig(t_high=0.5, t_low=l, min_size=2000, median_iter=9, plug6=False, lut_plug=True,
                             dust_after=2000) for l in (0.3, 0.4)]
        steps = [dict(median_iter=m) for m in (6, 12, 15, 20, 30)] + [dict(median_k=13), dict(plug6=True), dict(dust_after=0),
                 dict(dust_after=8000), dict(dust_after=20000), dict(t_low=0.2), dict(t_low=0.5), dict(t_high=0.4)]
        return run_stages(args, cases, stage1, steps, robust=True, min_gain=args.min_gain)
    if args.grid == "v6":     # grid v5 plus closing and hole filling, for tuning against the hole-filled labels
        # (data/val_closed: the training labels closed with a 3x3x3 cube, like the hidden test labels whose porous holes
        # the host filled). Against the raw labels guarded closing gave 0.0000 and plane fill -0.0003 (v5 notes); 1st
        # place gained +0.002 on the private board from closing. close_r 1.75 is a 3x3x3 closing, 3.25 is 1st place's.
        stage1 = [PostConfig(t_high=0.5, t_low=l, min_size=2000, median_iter=9, plug6=False, lut_plug=True,
                             dust_after=2000) for l in (0.3, 0.4)]
        steps = [dict(median_iter=m) for m in (6, 12, 15, 20, 30)] + [dict(median_k=13), dict(plug6=True), dict(dust_after=0),
                 dict(dust_after=8000), dict(dust_after=20000), dict(t_low=0.2), dict(t_low=0.5), dict(t_high=0.4),
                 dict(close_r=1.75), dict(close_r=3.25), dict(close_r=3.25, close_guard=True), dict(fill3d=True),
                 dict(plane_fill=True)]
        return run_stages(args, cases, stage1, steps, robust=True, min_gain=args.min_gain)
    if args.grid == "v3":     # M7 study 3: majority filter + 1st-place plug table; 20k dust, thickening, closing dropped
        # M7: majority x6 0.6800, x9 0.6877, x12 0.6898 (x9->x12 helps 4 of 13 volumes) -> start at x9, move robustly
        stage1 = [PostConfig(t_high=0.5, t_low=l, min_size=2000, median_iter=9, plug6=False, lut_plug=True,
                             dust_after=2000) for l in (0.3, 0.4)]
        # t_high 0.4: an under-confident model (our early snapshots: recall at 0.5 only 0.24-0.57) may need lower seeds.
        # Dropped: plug6 instead of the plug table (-0.004 on M7), per-sheet closing (-0.0035), padding (-0.113).
        # 30 is offered too: on M7 the robust rule accepts 9 -> 30 directly (+0.0104), so leaving it out would make the
        # 15-pass outcome an artefact of the candidate list (white paper, Section 5).
        steps = [dict(median_iter=m) for m in (6, 12, 15, 20, 30)] + [dict(median_k=13), dict(plug6=True), dict(dust_after=0),
                 dict(t_low=0.2), dict(t_low=0.5), dict(t_high=0.4)]
        return run_stages(args, cases, stage1, steps, robust=True, min_gain=args.min_gain)
    if args.grid == "v2":     # M7 study 2: majority filter x6 (+0.014), dust connectivity, then toggles
        stage1 = [PostConfig(t_high=0.5, t_low=l, min_size=s, dust_conn=k, plug6=True, median_iter=6)
                  for l, s, k in itertools.product((0.3, 0.4), (2000, 20000), (26, 6))]
        steps = [dict(median_iter=m) for m in (0, 3, 9)] + [dict(t_high=0.7), dict(t_low=0.2), dict(plug6=False)]
        return run_stages(args, cases, stage1, steps)
    if args.grid == "fast":   # M7 study: t_high irrelevant, plug6 always helps
        ths, tls, sizes = (0.5,), (0.3, 0.5), (2000, 20000)
    elif args.grid == "quick":
        ths, tls, sizes = (0.5, 0.7, 0.85), (0.3, 0.5), (2000, 20000)
    else:
        ths, tls, sizes = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9), (0.2, 0.3, 0.4, 0.5), (500, 2000, 8000, 20000)
    plug = args.grid == "fast"
    stage1 = [PostConfig(t_high=h, t_low=min(l, h), min_size=s, plug6=plug) for h, l, s in itertools.product(ths, tls, sizes)]
    steps = [dict(plane_fill=True), dict(fill3d=True)] + ([] if plug else [dict(plug6=True)]) + \
            ([] if args.grid == "fast" else [dict(plane_fill=True, plane_min_prob=0.1)])
    return run_stages(args, cases, stage1, steps)


def paired(res_a: dict, res_b: dict) -> dict:
    """Per-volume composite change from configuration a to b."""
    ids = sorted(set(res_a) & set(res_b))
    d = [res_b[i]["composite"] - res_a[i]["composite"] for i in ids]
    j = max(range(len(d)), key=lambda k: abs(d[k]))
    return {"mean": sum(d) / len(d), "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d),
            "without_largest": (sum(d) - d[j]) / max(len(d) - 1, 1)}


def robust_accept(p: dict, min_gain: float) -> bool:
    """A change must raise the mean by min_gain without resting on one volume: it helps at least as many volumes
    as it hurts, or it keeps min_gain when its largest single-volume change is left out. Topology gains are lumpy
    (one volume can flip from 0.5 to 0.9) while Surface Dice and VOI losses are systematic, so a mean-only rule
    over 13-22 volumes would chase noise."""
    return p["mean"] >= min_gain and (p["better"] >= p["worse"] or p["without_largest"] >= min_gain)


def run_stages(args, cases, stage1, steps, robust: bool = False, min_gain: float = 0.001):
    """Stage 1 grid, then greedy one-at-a-time toggles from the best configuration.

    robust=True accepts a toggle only if robust_accept() holds for its paired per-volume change; among the toggles
    of a round, the best mean that passes is taken."""
    stage1 = list({c.to_json(): c for c in stage1}.values())
    res = evaluate(stage1, cases, args.workers)
    best = PostConfig.from_dict(json.loads(summarise(res)[0]["config"]))
    best_mean = summarise({best.to_json(): res[best.to_json()]})[0]["mean"]

    history = [{"stage": "threshold", "config": asdict(best), "mean": best_mean}]
    improved = True
    while improved:
        improved = False
        trials = [replace(best, **s) for s in steps]
        trials = [t for t in trials if t != best]
        r2 = evaluate(trials, cases, args.workers)
        res.update(r2)
        for top in summarise(r2) if r2 else []:
            cand = PostConfig.from_dict(json.loads(top["config"]))
            p = paired(res[best.to_json()], res[cand.to_json()])
            ok = robust_accept(p, min_gain) if robust else top["mean"] > best_mean + 1e-4
            if ok:
                best, best_mean = cand, top["mean"]
                history.append({"stage": "toggle", "config": asdict(best), "mean": best_mean, "paired": p})
                improved = True
                break
            if not robust:
                break
            history.append({"stage": "rejected", "config": asdict(cand), "mean": top["mean"], "paired": p})

    table = summarise(res)
    with open(args.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (args.out / "best.json").write_text(json.dumps(asdict(best), indent=2))
    (args.out / "report.json").write_text(json.dumps({
        "cases": [c[0] for c in cases], "history": history,
        "per_case_best": res[best.to_json()]}, indent=2))
    print(json.dumps({"best": asdict(best), "mean": best_mean, "n_cases": len(cases)}, indent=2))


if __name__ == "__main__":
    main()
