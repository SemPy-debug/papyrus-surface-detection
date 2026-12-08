"""Score cached probabilities with one frozen postprocessing config (official v15 scorer, cached).

    work/metric/venv/bin/python -m nnunet_comparison.score_fixed --prob DIR --manifest M --config cfg.json \
        --out DIR [--ids ...] [--workers 2]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from nnunet_comparison import tune_postprocess as tp
from nnunet_comparison.sheet_postprocess import PostConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = PostConfig.from_dict(json.loads(args.config.read_text()))
    with open(args.manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") == args.split and (not args.ids or r["id"] in args.ids)]
    cases = [(r["id"], str(args.prob / f"{r['id']}.npy"), r["label"]) for r in rows if (args.prob / f"{r['id']}.npy").exists()]
    args.out.mkdir(parents=True, exist_ok=True)
    tp.CACHE = args.out / "cache"
    tp.CACHE.mkdir(exist_ok=True)
    res = tp.evaluate([cfg], cases, args.workers)
    summary = tp.summarise(res)[0]
    summary["per_case"] = {cid: round(s["composite"], 4) for cid, s in res[cfg.to_json()].items()}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
