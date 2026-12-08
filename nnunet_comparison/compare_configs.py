"""Paired, per-volume comparison of two scored post-processing configurations.

Reads the per-volume official scores that score_fixed / tune_postprocess cached, so nothing is rescored.
Reports the mean difference, how many volumes improve, and the difference with the single largest
change left out, because one volume whose topology becomes exactly right can dominate a 13-volume mean.

    python -m nnunet_comparison.compare_configs --a post/m7var2:post/cfgs/m7_med6.json \
        --b post/q_m7:post/cfgs/m7_med6_lut_d2k.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

from nnunet_comparison.sheet_postprocess import PostConfig


def cached_scores(spec: str) -> dict[str, dict]:
    """spec = '<scoring output dir>:<config json>' -> {case id: cached score dict}."""
    out_dir, cfg_path = spec.split(":", 1)
    with open(cfg_path) as f:
        key = PostConfig.from_dict(json.load(f)).to_json()
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    files = glob.glob(os.path.join(out_dir, "cache", f"*_{h}.json"))
    res = {}
    for p in files:
        with open(p) as f:
            res[os.path.basename(p).rsplit("_", 1)[0]] = json.load(f)
    return res


def compare(a: dict[str, dict], b: dict[str, dict], metric: str = "composite") -> dict:
    ids = sorted(set(a) & set(b))
    if not ids:
        raise SystemExit("No volume is scored under both configurations")
    d = {i: b[i][metric] - a[i][metric] for i in ids}
    vals = sorted(d.values(), key=abs)
    rest = vals[:-1]
    return {
        "volumes": len(ids),
        "mean_a": sum(a[i][metric] for i in ids) / len(ids),
        "mean_b": sum(b[i][metric] for i in ids) / len(ids),
        "mean_diff": sum(vals) / len(vals),
        "b_better": sum(v > 0 for v in vals),
        "b_worse": sum(v < 0 for v in vals),
        "mean_diff_without_largest": sum(rest) / len(rest) if rest else None,
        "largest": max(d.items(), key=lambda kv: abs(kv[1])),
        "per_volume": d,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True, help="baseline '<dir>:<config.json>'")
    ap.add_argument("--b", required=True, help="challenger '<dir>:<config.json>'")
    ap.add_argument("--metric", default="composite", choices=("composite", "toposcore", "surface_dice", "voi_score"))
    args = ap.parse_args()
    r = compare(cached_scores(args.a), cached_scores(args.b), args.metric)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
