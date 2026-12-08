"""Gap-weighted variant of the SSL trainer: extra cross-entropy on background voxels between two different sheets.

nnUNetTrainerSheetGap is nnUNetTrainerSheetSSL (same network, plans, data and schedule, so checkpoints load strictly
and the stock predictor works unchanged) plus one loss term aimed at merged sheets. In every training patch the
labelled surface voxels are split into 26-connected components. A background voxel (not ignore) is a gap voxel when
its k^3 window (SHEET_GAP_K, default 5) holds voxels of two or more different components. The loss adds
SHEET_GAP_LAMBDA (default 0.5) times the mean cross-entropy towards background of the full-resolution output over
the gap voxels of the batch. Holes inside one sheet are not gap voxels (one component on both sides), so the term
does not discourage closing them. Bridges between sheets cost the official score twice: they merge instances (VOI)
and add tunnels (TopoScore).
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from nnunet_comparison.trainers.nnUNetTrainerSheet import nnUNetTrainerSheetSSL

_BIG = np.iinfo(np.int32).max


def gap_mask(label: np.ndarray, k: int = 5) -> np.ndarray:
    """uint8 mask of background voxels (label 0) whose k^3 window touches two or more 26-connected sheets (label 1)."""
    import cc3d
    fg = label == 1
    if not fg.any():
        return np.zeros(label.shape, np.uint8)
    lab = cc3d.connected_components(fg, connectivity=26).astype(np.int32)
    if lab.max() < 2:
        return np.zeros(label.shape, np.uint8)
    hi = ndi.maximum_filter(lab, size=k, mode="constant", cval=0)
    lo = ndi.minimum_filter(np.where(fg, lab, _BIG), size=k, mode="constant", cval=_BIG)
    return ((label == 0) & (hi > 0) & (lo < _BIG) & (hi != lo)).astype(np.uint8)


class _GapTransform:
    """Appends the gap mask as a second segmentation channel (before the deep-supervision downsampling)."""

    def __init__(self, k: int):
        self.k = k

    def __call__(self, **data_dict):
        seg = data_dict["segmentation"]
        arr = seg[0].numpy() if torch.is_tensor(seg) else np.asarray(seg[0])
        gap = gap_mask(np.rint(arr).astype(np.int16), self.k).astype(arr.dtype)
        both = np.stack([arr, gap])
        data_dict["segmentation"] = torch.from_numpy(both) if torch.is_tensor(seg) else both
        return data_dict


class _GapLoss(nn.Module):
    def __init__(self, base: nn.Module, lam: float):
        super().__init__()
        self.base = base
        self.lam = lam
        self.last = {}

    def forward(self, output, target):
        listed = isinstance(target, (list, tuple))
        tgts = list(target) if listed else [target]
        seg = [t[:, :1] for t in tgts]
        loss = self.base(output, seg if listed else seg[0])
        t0 = tgts[0]
        if t0.shape[1] < 2:  # validation batches carry plain labels
            return loss
        o0 = (output[0] if isinstance(output, (list, tuple)) else output).float()
        gap = t0[:, 1] > 0.5
        n = gap.sum()
        if n == 0:
            self.last = {"gap_ce": 0.0, "gap_frac": 0.0}
            return loss
        ce = F.cross_entropy(o0, torch.zeros(gap.shape, dtype=torch.long, device=o0.device), reduction="none")
        l_gap = (ce * gap).sum() / n
        self.last = {"gap_ce": float(l_gap.detach()), "gap_frac": float(n) / gap.numel()}
        return loss + self.lam * l_gap


class nnUNetTrainerSheetGap(nnUNetTrainerSheetSSL):
    def _build_loss(self):
        return _GapLoss(super()._build_loss(), float(os.environ.get("SHEET_GAP_LAMBDA", 0.5)))

    @staticmethod
    def get_training_transforms(*args, **kwargs):
        compose = nnUNetTrainer.get_training_transforms(*args, **kwargs)
        ts = compose.transforms
        idx = next((i for i, t in enumerate(ts) if type(t).__name__ == "DownsampleSegForDSTransform"), len(ts))
        ts.insert(idx, _GapTransform(int(os.environ.get("SHEET_GAP_K", 5))))
        return compose

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        if self.loss.last:
            self.print_to_log_file("gap term (last batch): " + ", ".join(f"{k}={v:.4f}" for k, v in self.loss.last.items()))
