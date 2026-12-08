"""rg_local.py (5 Dec 2026, report-only): the runner-up's published LOCAL interpolation (their selected 0.622 private
entry, Kaggle notebook mariusheuser/local-interpolation-interference, kernel 110837702, Apache-2.0 per Kaggle's
default) on our probabilities. Loads only the definitions of code cells 0-2 and topo_postprocess/
build_anisotropic_struct of cell 3 from the pinned download (SHA-256 checked); the Kaggle prediction code never runs.
Serial and seeded (np.random seed 42, one numba/BLAS thread), as nnunet_comparison/runnerup_global.py does."""
import ast
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np

NOTEBOOK = Path.home() / "vesuvius-work/third_party_dl/runnerup_local/local-interpolation-interference.ipynb"
NOTEBOOK_SHA = "3bbef904b34157af59cdc12437f01b926ed1292b48db92b0c9b25c87d1d1e1dd"
SEED = 42


@lru_cache(maxsize=1)
def upstream():
    data = NOTEBOOK.read_bytes()
    if hashlib.sha256(data).hexdigest() != NOTEBOOK_SHA:
        raise ValueError("local-interpolation notebook differs from the pinned download")
    cells = [c for c in json.loads(data)["cells"] if c.get("cell_type") == "code"]
    trees = [ast.parse("".join(c["source"])) for c in cells]
    body = []
    for t in trees[:3]:
        for n in t.body:
            if not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
                raise ValueError("unexpected top-level statement in a definition cell")
            body.append(n)
    keep = [n for n in trees[3].body if isinstance(n, (ast.Import, ast.ImportFrom))
            or (isinstance(n, ast.FunctionDef) and n.name in {"build_anisotropic_struct", "topo_postprocess"})]
    if sum(isinstance(n, ast.FunctionDef) for n in keep) != 2:
        raise ValueError("topo_postprocess/build_anisotropic_struct not found")
    keep = [n for n in keep if not (isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("nnunetv2"))
            and not (isinstance(n, ast.Import) and any(a.name in ("torch", "tifffile", "tqdm") for a in n.names))]
    mod = ModuleType("runnerup_local_110837702")
    mod.__file__ = str(NOTEBOOK)
    sys.modules[mod.__name__] = mod
    exec(compile(ast.fix_missing_locations(ast.Module(body=[*body, *keep], type_ignores=[])), str(NOTEBOOK), "exec"),
         mod.__dict__)
    return mod


def recipe(prob, base=None):
    """Published local recipe (notebook cell 3): 0.2 base (or `base` in its place), 0.5/0.6/0.7 alternatives,
    3D hole fill, crop, patch-wise fitting (cube 80, overlap 40, border 8, grid 80, Dice/coverage 0.75/0.75,
    alternatives 0.45/0.80), dust 1000, pad."""
    import numba
    from scipy.ndimage import binary_fill_holes
    from skimage import morphology
    from threadpoolctl import threadpool_limits
    m = upstream()
    state, prior = np.random.get_state(), numba.get_num_threads()
    try:
        np.random.seed(SEED)
        numba.set_num_threads(1)
        with threadpool_limits(1):
            def seg(t_low):
                s = m.topo_postprocess(prob, T_low=t_low, T_high=0.83, z_radius=1, xy_radius=0, dust_min_size=100)
                s = m.zero_volume_faces(s.astype(bool), thickness=3)
                return morphology.remove_small_objects(s.astype(bool), min_size=1000, connectivity=3)
            if base is None:
                pred = seg(0.2)
            else:
                pred = m.zero_volume_faces(np.asarray(base).astype(bool), thickness=3)
                pred = morphology.remove_small_objects(pred, min_size=1000, connectivity=3)
            alts = [seg(t)[3:-3, 3:-3, 3:-3] for t in (0.5, 0.6, 0.7)]
            pred = binary_fill_holes(pred)[3:-3, 3:-3, 3:-3]
            if not pred.any():
                return np.zeros(prob.shape, np.uint8)
            pred, _, _ = m.process_multiple_components_patchwise(
                volume=pred, alternative_volumes=alts, cube_size=80, overlap=40, border_thickness=8,
                grid_resolution=80, thickness=3, smoothing=1.0, samples_per_edge=8, min_dice=0.75, min_coverage=0.75,
                alt_min_dice=0.45, alt_min_coverage=0.80, min_component_size=100, use_parallel=False, n_jobs=1)
            pred = morphology.remove_small_objects(pred, min_size=1000, connectivity=3)
            return np.pad(pred, 3).astype(np.uint8)
    finally:
        np.random.set_state(state)
        numba.set_num_threads(prior)
