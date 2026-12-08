import json

import numpy as np
from scipy import ndimage as ndi

from nnunet_comparison.sheet_postprocess import PostConfig, postprocess, split_cores

S26 = np.ones((3, 3, 3), bool)


def _two_sheets():
    m = np.zeros((32, 32, 32), bool)
    prob = np.zeros(m.shape, np.float32)
    m[8:10] = True; m[14:16] = True                 # two 2-voxel sheets
    prob[m] = 0.9
    m[10:14, 15:17, 15:17] = True                   # a thin bridge between them
    prob[10:14, 15:17, 15:17] = 0.4
    return m, prob


def test_bridge_is_cut_without_contact():
    m, prob = _two_sheets()
    assert ndi.label(m, S26)[1] == 1
    out = split_cores(m, prob, 0.7, 10)
    lab, n = ndi.label(out, S26)
    assert n == 2                                     # the merge is split
    a, b = lab == lab[8, 0, 0], lab == lab[15, 0, 0]
    assert lab[8, 0, 0] != lab[15, 0, 0]
    assert not (ndi.binary_dilation(a, S26) & b).any()   # no 26-contact left
    assert out[8:10].sum() >= 0.97 * 2 * 32 * 32 and out[14:16].sum() >= 0.97 * 2 * 32 * 32  # sheets kept


def test_single_core_unchanged_and_small_seeds_ignored():
    m, prob = _two_sheets()
    prob[14:16] = 0.5                                 # second sheet below the seed threshold: one seed only
    assert np.array_equal(split_cores(m, prob, 0.7, 10), m)
    m2, prob2 = _two_sheets()
    assert np.array_equal(split_cores(m2, prob2, 0.7, 10 ** 6), m2)   # seeds too small to count


def test_option_is_cache_neutral_and_runs_in_pipeline():
    assert "split_core" not in json.loads(PostConfig().to_json())     # old cache keys unchanged
    cfg = PostConfig(t_high=0.5, t_low=0.3, min_size=10, split_core=0.7, split_min=10)
    assert "split_core" in json.loads(cfg.to_json())
    m, prob = _two_sheets()
    prob[~m] = 0.0
    out = postprocess(prob, cfg)
    assert ndi.label(out, S26)[1] == 2
