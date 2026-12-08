"""Average the network weights of several nnU-Net checkpoints (weight averaging in the style of SWA / model soups).

    python -m nnunet_comparison.average_checkpoints --out fold_1/avg.pth ep3600.pth ep3800.pth ep4000.pth
    python -m nnunet_comparison.average_checkpoints --out fold_1/mix.pth final128.pth final256.pth --weights 0.5 0.5

Uses: snapshots from the low-learning-rate end of one run, or an interpolation between a model and its fine-tuned
version (same architecture; the fine-tune starts from the first model's weights, so both lie in one basin).
The output keeps the last checkpoint's metadata (trainer name, init args incl. configuration, epoch, mirroring
axes) and drops optimizer and grad-scaler state: it loads for inference (nnUNetPredictor, sheet_predict, the Kaggle
packager) but cannot resume training. nnU-Net's ResEnc uses instance normalisation without running statistics,
so averaged weights need no normalisation recalibration. Non-float tensors are copied from the last checkpoint.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

DROP = ("network_weights", "optimizer_state", "grad_scaler_state")


def average(paths: list[Path], weights: list[float] | None = None) -> dict:
    weights = [1.0] * len(paths) if weights is None else [float(w) for w in weights]
    if len(paths) < 2 or len(weights) != len(paths) or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError("need two or more checkpoints and one non-negative weight per checkpoint")
    total = sum(weights)
    acc: dict[str, torch.Tensor] = {}
    ref: dict[str, torch.Tensor] = {}
    last: dict = {}
    for i, (path, w) in enumerate(zip(paths, weights)):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["network_weights"]
        if i == 0:
            ref = {k: v for k, v in sd.items()}
        elif set(sd) != set(ref):
            raise ValueError(f"{path}: parameter names differ from {paths[0]}")
        for k, v in sd.items():
            if v.shape != ref[k].shape:
                raise ValueError(f"{path}: shape of {k} is {tuple(v.shape)}, expected {tuple(ref[k].shape)}")
            if v.is_floating_point():
                acc[k] = acc.get(k, 0) + v.detach().to(torch.float64) * (w / total)
            else:
                acc[k] = v.clone()
        last = ck
    out = {k: v for k, v in last.items() if k not in DROP}
    out["network_weights"] = {k: (acc[k].to(ref[k].dtype) if ref[k].is_floating_point() else acc[k]) for k in ref}
    out["averaged_from"] = [Path(p).name for p in paths]
    out["average_weights"] = weights
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", nargs="*", type=float)
    a = ap.parse_args()
    ck = average(a.checkpoints, a.weights)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.out)
    print(f"wrote {a.out}: average of {ck['averaged_from']} with weights {ck['average_weights']}")


if __name__ == "__main__":
    main()
