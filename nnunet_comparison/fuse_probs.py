"""Average saved surface probabilities of several models (a probability ensemble, as the Kaggle notebook fuses them).

    python -m nnunet_comparison.fuse_probs --out prob/ens_128_256 prob/final128:0.5 prob/ft256_final:0.5

Each input is a sheet_predict output folder (<id>.npy float16 class-1 probability, <id>.json). For every id present
in all inputs it writes the weighted mean as float16 <out>/<id>.npy and copies the first input's <id>.json.
--mode logit averages log-odds instead (probabilities clipped to [1e-4, 1 - 1e-4], the mean mapped back through the
sigmoid): a weighted geometric mean of the odds, which lets one confident model outvote an unsure one.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np


def fuse(inputs: list[tuple[Path, float]], out: Path, mode: str = "prob") -> list[str]:
    total = sum(w for _, w in inputs)
    if not inputs or total <= 0 or min(w for _, w in inputs) < 0:
        raise ValueError("need inputs with non-negative weights")
    if mode not in ("prob", "logit"):
        raise ValueError(f"unknown mode {mode}")
    ids = sorted(set.intersection(*[{p.stem for p in d.glob("*.npy") if not p.name.endswith(".tmp.npy")}
                                    for d, _ in inputs]))
    out.mkdir(parents=True, exist_ok=True)
    for cid in ids:
        acc = None
        for d, w in inputs:
            a = np.load(d / f"{cid}.npy").astype(np.float32)
            if mode == "logit":
                a = np.clip(a, 1e-4, 1 - 1e-4)
                a = np.log(a) - np.log1p(-a)
            a *= w / total
            if acc is not None and a.shape != acc.shape:
                raise ValueError(f"{cid}: shape {a.shape} in {d} differs from {acc.shape}")
            acc = a if acc is None else acc + a
        if mode == "logit":
            acc = 1.0 / (1.0 + np.exp(-acc))
        np.save(out / f"{cid}.npy", acc.astype(np.float16))
        meta = inputs[0][0] / f"{cid}.json"
        if meta.exists():
            shutil.copy(meta, out / f"{cid}.json")
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="DIR:WEIGHT")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("prob", "logit"), default="prob")
    a = ap.parse_args()
    ins = [(Path(s.rsplit(":", 1)[0]), float(s.rsplit(":", 1)[1])) for s in a.inputs]
    ids = fuse(ins, a.out, a.mode)
    print(f"fused {len(ids)} volumes into {a.out} ({a.mode} mean)")


if __name__ == "__main__":
    main()
