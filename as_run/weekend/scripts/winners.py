#!/usr/bin/env python3
"""winners.py (5 Dec 2026, report-only): per-volume official v15 of several arms and the winner on each volume.

    python3 winners.py --manifest M ARM=SCOREDIR [ARM=SCOREDIR ...] [--ref ARM] [--csv OUT.csv]

Each SCOREDIR holds cache/<id>_<key>.json with one record per volume (score_fixed / score_masks layout). Prints one
row per volume (scroll, each arm's v15, winner, change of every arm against --ref), then per-arm means, per-scroll
means, win counts, and the paired summary against --ref (mean change, better/worse, worst single-volume change,
change without the largest single change, term changes).
"""
import argparse
import csv
import glob
import json
import os
from statistics import mean


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "cache", "*.json")):
        cid = os.path.basename(f).split("_")[0]
        if cid in out:
            raise SystemExit(f"{d}: two records for {cid}")
        out[cid] = json.load(open(f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--csv")
    ap.add_argument("arms", nargs="+")
    a = ap.parse_args()
    arms = [x.split("=", 1) for x in a.arms]
    names = [n for n, _ in arms]
    data = {n: load(d) for n, d in arms}
    ref = a.ref or names[0]
    rows = [(r["id"], r["scroll_id"]) for r in csv.DictReader(open(a.manifest))]
    ids = [(i, s) for i, s in rows if all(i in data[n] for n in names)]
    missing = [i for i, _ in rows if (i, _) not in ids]
    w = max(len(n) for n in names) + 1
    print(f"{'volume':>11} {'scroll':>6} " + " ".join(f"{n:>{w}}" for n in names) + f"  {'winner':>{w}}")
    wins = {n: 0 for n in names}
    table = []
    for i, s in ids:
        v = {n: data[n][i]["composite"] for n in names}
        best = max(v, key=v.get)
        wins[best] += 1
        table.append((i, s, v, best))
        print(f"{i:>11} {s:>6} " + " ".join(f"{v[n]:>{w}.4f}" for n in names) + f"  {best:>{w}}")
    print(f"{'mean':>18} " + " ".join(f"{mean(t[2][n] for t in table):>{w}.4f}" for n in names))
    for sc in sorted({s for _, s in ids}):
        sel = [t for t in table if t[1] == sc]
        print(f"{'scroll ' + sc:>18} " + " ".join(f"{mean(t[2][n] for t in sel):>{w}.4f}" for n in names)
              + f"  (n={len(sel)})")
    print("wins: " + ", ".join(f"{n} {wins[n]}" for n in names))
    for n in names:
        if n == ref:
            continue
        d = [t[2][n] - t[2][ref] for t in table]
        j = max(range(len(d)), key=lambda k: abs(d[k]))
        terms = {k: mean(data[n][i][k] - data[ref][i][k] for i, _ in ids) for k in ("toposcore", "surface_dice", "voi_score")}
        per_scroll = {sc: mean(t[2][n] - t[2][ref] for t in table if t[1] == sc) for sc in sorted({s for _, s in ids})}
        print(f"{n} vs {ref}: paired {mean(d):+.4f}, better {sum(x > 0 for x in d)} / worse {sum(x < 0 for x in d)}, "
              f"worst {min(d):+.4f}, without largest {(sum(d) - d[j]) / max(len(d) - 1, 1):+.4f}; "
              f"topo {terms['toposcore']:+.4f} sdice {terms['surface_dice']:+.4f} voi {terms['voi_score']:+.4f}; "
              + " ".join(f"{sc} {x:+.4f}" for sc, x in per_scroll.items()))
    if missing:
        print(f"not in every arm (left out): {len(missing)} volumes")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["id", "scroll_id"] + [f"v15_{n}" for n in names] + ["winner"])
            for i, s, v, best in table:
                wr.writerow([i, s] + [f"{v[n]:.6f}" for n in names] + [best])


if __name__ == "__main__":
    main()
