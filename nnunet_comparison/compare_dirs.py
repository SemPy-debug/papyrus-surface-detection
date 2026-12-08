"""Compare two scored variants from their score_fixed output folders with the robust paired rule.

    python -m nnunet_comparison.compare_dirs BASE_DIR CAND_DIR [--min-gain 0.001]

Each folder is the --out of one score_fixed run (one post-processing configuration): its cache/ holds one JSON per
volume with the official metric's components. The volumes both folders share are paired; the output gives both means
with their components, the paired change, better/worse counts, the change without its largest single-volume change,
and the verdict of tune_postprocess.robust_accept (the rule used for every selection in this project).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nnunet_comparison.tune_postprocess import robust_accept

KEYS = ("composite", "toposcore", "surface_dice", "voi_score", "voi_merge", "voi_split")


def load(folder: Path) -> dict:
    out = {}
    for f in sorted((folder / "cache").glob("*.json")):
        cid = f.name.split("_")[0]
        if cid in out:
            raise ValueError(f"{folder} holds more than one configuration (volume {cid} twice)")
        out[cid] = json.loads(f.read_text())
    if not out:
        raise ValueError(f"no scored volumes in {folder}/cache")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", type=Path)
    ap.add_argument("cand", type=Path)
    ap.add_argument("--min-gain", type=float, default=0.001)
    a = ap.parse_args()
    b, c = load(a.base), load(a.cand)
    ids = sorted(set(b) & set(c))
    d = [c[i]["composite"] - b[i]["composite"] for i in ids]
    j = int(np.argmax(np.abs(d)))
    p = {"n": len(ids), "mean": float(np.mean(d)), "better": int(sum(x > 0 for x in d)), "worse": int(sum(x < 0 for x in d)),
         "without_largest": float((sum(d) - d[j]) / max(len(d) - 1, 1))}
    for name, s in (("base", b), ("cand", c)):
        m = {k: round(float(np.mean([s[i][k] for i in ids])), 4) for k in KEYS if k in s[ids[0]]}
        print(f"{name}: {m}")
    print(f"paired on {p['n']} volumes: {p['mean']:+.4f}, better {p['better']} / worse {p['worse']}, "
          f"without largest {p['without_largest']:+.4f} -> {'ACCEPT' if robust_accept(p, a.min_gain) else 'REJECT'}")


if __name__ == "__main__":
    main()
