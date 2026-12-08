"""Squeeze-augmented variant of the SSL trainer: per-axis compression that brings neighbouring sheets closer.

nnUNetTrainerSheetSqueeze is nnUNetTrainerSheetSSL (same network, plans, data, loss and schedule, so checkpoints load
strictly and the stock predictor works unchanged) with one change to nnU-Net's spatial augmentation. nnU-Net scales a
patch with probability 0.2 by one factor in 0.7-1.4 on every axis. Here a patch is scaled with probability
SHEET_SQUEEZE_P (default 0.35); half of these keep nnU-Net's isotropic scaling, the other half are scaled per axis:
each axis independently stays at 1 with probability 2/3 or receives a factor in 1.1-SHEET_SQUEEZE_MAX (default 1.4).
The factor multiplies the sampling grid, so a factor above 1 fits more of the volume into the patch along that axis:
the content is compressed. Compression along a direction that crosses the sheets narrows the spacing between
neighbouring sheets, the configuration in which the model merges them (VOI merge, bridges that add tunnels).
"""
from __future__ import annotations

import os

import numpy as np
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from nnunet_comparison.trainers.nnUNetTrainerSheet import nnUNetTrainerSheetSSL


class SqueezeScale:
    """Scale sampler for SpatialTransform: called once with dim=None for isotropic scaling, else once per axis."""

    def __init__(self, max_squeeze: float = 1.4, p_axis: float = 1 / 3):
        self.max_squeeze = max_squeeze
        self.p_axis = p_axis

    def __call__(self, image=None, dim=None) -> float:
        if dim is None:
            return float(np.random.uniform(0.7, 1.4))
        if np.random.uniform() >= self.p_axis:
            return 1.0
        return float(np.random.uniform(1.1, self.max_squeeze))


class nnUNetTrainerSheetSqueeze(nnUNetTrainerSheetSSL):
    @staticmethod
    def get_training_transforms(*args, **kwargs):
        compose = nnUNetTrainer.get_training_transforms(*args, **kwargs)
        st = next(t for t in compose.transforms if isinstance(t, SpatialTransform))
        st.p_scaling = float(os.environ.get("SHEET_SQUEEZE_P", 0.35))
        st.p_synchronize_scaling_across_axes = 0.5
        st.scaling = SqueezeScale(float(os.environ.get("SHEET_SQUEEZE_MAX", 1.4)))
        return compose
