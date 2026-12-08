"""Component-wise sheet fitting after the frozen post-processing (PostConfig.fit_sheets; off by default).

The fitting is the runner-up's published global interpolation (Marius Heuser and Duong Nguyen, Vesuvius Challenge
Surface Detection, 2nd place; Kaggle notebook "Interference with global interpolation", version 300668972, Apache
License 2.0, pinned in third_party/runnerup_global with its licence and notice). Only the notebook's definitions are
loaded from the pinned file (SHA-256 checked); its Kaggle prediction code never runs. This module supplies our own
post-processed mask as the base segmentation in place of the notebook's 0.2 hysteresis base, keeps every other
published step and parameter (face zeroing, dust 1000, 3D hole fill, face crop, fitting of each component that has a
tunnel or hole with the 0.5 and 0.7 hysteresis segmentations as the fallbacks for merged sheets, dust 2000), and runs
serially with a fixed seed so that a mask is reproducible bit for bit.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np

NOTEBOOK = Path(__file__).resolve().parents[1] / "third_party/runnerup_global/global-300668972.ipynb"
NOTEBOOK_SHA = "18bd4fb8ce81b8c49e1e24709b48937376d704e0b1aa7fa69fc379cc9f91191d"
SEED = 42


@lru_cache(maxsize=1)
def upstream() -> ModuleType:
    """The notebook's fitting definitions (cell 0) and its topo_postprocess/build_anisotropic_struct (cell 1)."""
    data = NOTEBOOK.read_bytes()
    if hashlib.sha256(data).hexdigest() != NOTEBOOK_SHA:
        raise ValueError(f"{NOTEBOOK} differs from the published version 300668972")
    functions, inference = [ast.parse("".join(c["source"])) for c in json.loads(data)["cells"]]
    picked = [n for n in inference.body if isinstance(n, ast.FunctionDef)
              and n.name in {"build_anisotropic_struct", "topo_postprocess"}]
    if len(picked) != 2:
        raise ValueError("unexpected notebook postprocessing functions")
    module = ModuleType("runnerup_global_fit_300668972")
    module.__file__ = str(NOTEBOOK)
    from skimage import morphology
    import scipy.ndimage as ndi
    module.morphology, module.ndi = morphology, ndi
    sys.modules[module.__name__] = module
    tree = ast.fix_missing_locations(ast.Module(body=[*functions.body, *picked], type_ignores=[]))
    exec(compile(tree, str(NOTEBOOK), "exec"), module.__dict__)
    return module


def fit_sheets(prob: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Fit the components of `base` that have tunnels or holes (published global interpolation, our base mask)."""
    import numba
    from scipy.ndimage import binary_fill_holes
    from skimage import morphology
    from threadpoolctl import threadpool_limits
    base = np.asarray(base).astype(bool)
    if base.ndim != 3 or min(base.shape) <= 6 or not base.any():
        return base.astype(np.uint8)
    m = upstream()
    state, prior = np.random.get_state(), numba.get_num_threads()
    try:
        np.random.seed(SEED)
        numba.set_num_threads(1)
        with threadpool_limits(1):
            pred = m.zero_volume_faces(base, thickness=3)
            pred = morphology.remove_small_objects(pred, min_size=1000, connectivity=3)
            alts = []
            for t_low in (0.5, 0.7):
                a = m.topo_postprocess(prob, T_low=t_low, T_high=0.83, z_radius=1, xy_radius=0, dust_min_size=100)
                a = m.zero_volume_faces(a.astype(bool), thickness=3)
                a = morphology.remove_small_objects(a.astype(bool), min_size=1000, connectivity=3)
                alts.append(a[3:-3, 3:-3, 3:-3])
            pred = binary_fill_holes(pred)[3:-3, 3:-3, 3:-3]
            if not pred.any():
                return np.zeros(base.shape, np.uint8)
            pred = m.process_multiple_components_parallel(
                pred, grid_resolution=100, thickness=3, smoothing=1.0, overlap_buffer=0, min_coverage=0.65,
                min_dice=0.7, max_distance=10, alternative_volumes=alts, use_parallel=False, n_jobs=1,
                alt_min_coverage=0.75, alt_min_dice=0.45, samples_per_edge=8)
            pred = morphology.remove_small_objects(pred[0], min_size=2000, connectivity=3)
            return np.pad(pred, 3).astype(np.uint8)
    finally:
        np.random.set_state(state)
        numba.set_num_threads(prior)
