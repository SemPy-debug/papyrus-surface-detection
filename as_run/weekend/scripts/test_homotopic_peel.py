"""Tests of the homotopic peel (nnunet_comparison/homotopic_peel.py) and its PostConfig option."""
import json

import numpy as np
import pytest
from scipy import ndimage as ndi

from nnunet_comparison.homotopic_peel import OFFSETS, hpeel, simple_lut
from nnunet_comparison.sheet_postprocess import PostConfig, postprocess
from nnunet_comparison.topo_proxy import betti, betti_tiles

cc3d = pytest.importorskip("cc3d")


def _lookup(code):
    lut = simple_lut()
    return bool((lut[code >> 3] >> (code & 7)) & 1)


def test_table_matches_brute_force_topology():
    """A voxel the table calls simple can be deleted without changing the Betti numbers of a padded window under
    (6,26), nor those of the complement with the voxel added (the (26,6) side, by duality of simple points)."""
    rng = np.random.default_rng(1)
    for k in range(3000):
        nb = rng.random(26) < (0.25, 0.5, 0.75)[k % 3]
        code = int(sum(int(b) << j for j, b in enumerate(nb)))
        w = np.zeros((5, 5, 5), bool)
        for j, (dz, dy, dx) in enumerate(OFFSETS):
            w[2 + dz, 2 + dy, 2 + dx] = nb[j]
        w[2, 2, 2] = True
        w2 = w.copy()
        w2[2, 2, 2] = False
        c, c2 = ~w, ~w2
        for v in (c, c2):
            v[[0, -1], :, :] = v[:, [0, -1], :] = v[:, :, [0, -1]] = False
        if _lookup(code):
            assert betti(w, essential=False) == betti(w2, essential=False)
            assert betti(c2, essential=False) == betti(c, essential=False)


def test_isolated_and_interior_voxels_are_not_simple():
    assert not _lookup(0)                      # deleting an isolated voxel removes a component
    assert not _lookup((1 << 26) - 1)          # deleting a fully surrounded voxel creates a cavity


def _sheet(n=64, thick=5.0, seed=0, holes=True):
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[:n, :n, :n]
    d = np.abs((z - n / 2) + 0.35 * (y - n / 2) - 0.25 * (x - n / 2)) / np.sqrt(1 + 0.35 ** 2 + 0.25 ** 2)
    prob = np.exp(-(d / (thick / 2)) ** 2) + 0.1 * ndi.gaussian_filter(rng.standard_normal((n, n, n)), 1.5)
    m = d <= thick / 2
    if holes:
        for cy, cx in ((20, 20), (40, 44)):
            m[:, cy - 2:cy + 3, cx - 2:cx + 3] = False
    return m, np.clip(prob, 0, 1).astype(np.float32)


@pytest.mark.parametrize("tau,layers", [(0.5, 1), (0.7, 2), (1.01, 3)])
def test_peel_preserves_topology_and_only_removes(tau, layers):
    m, prob = _sheet()
    m2, removed = hpeel(m, prob, tau, layers)
    assert removed == int(m.sum() - m2.sum()) and removed > 0
    assert not (m2 & ~m).any()
    assert np.array_equal(betti_tiles(m), betti_tiles(m2))
    count = lambda v: int(cc3d.connected_components(v, connectivity=26, return_N=True)[1])
    assert count(m) == count(m2)


def test_peel_thins_a_thick_sheet_but_keeps_it():
    m, prob = _sheet(holes=False, thick=7.0)
    m2, _ = hpeel(m, prob, 1.01, 2)            # every boundary voxel is a candidate
    assert 0 < m2.sum() < m.sum()
    assert np.array_equal(betti_tiles(m), betti_tiles(m2))


def test_noop_cases():
    m, prob = _sheet()
    for layers in (0, -1):
        m2, removed = hpeel(m, prob, 0.5, layers)
        assert removed == 0 and np.array_equal(m2, m)
    m2, removed = hpeel(np.zeros_like(m), prob, 0.5, 2)
    assert removed == 0 and not m2.any()
    m2, removed = hpeel(m, prob, 0.0, 2)        # no probability is below 0
    assert removed == 0 and np.array_equal(m2, m)


def test_octant_cut_and_border_voxels_are_never_removed():
    m, prob = _sheet()
    m2, _ = hpeel(m, prob, 1.01, 3)
    n = m.shape[0]
    c = n // 2 + n % 2
    for ax in range(3):
        sl = [slice(None)] * 3
        sl[ax] = slice(c - 1, c + 1)
        assert np.array_equal(m[tuple(sl)], m2[tuple(sl)])
        for edge in (0, n - 1):
            sl = [slice(None)] * 3
            sl[ax] = edge
            assert np.array_equal(m[tuple(sl)], m2[tuple(sl)])


def test_postconfig_keys_unchanged_when_off():
    cfg = {"t_high": 0.5, "t_low": 0.3, "min_size": 2000, "median_iter": 9, "lut_plug": True, "dust_after": 2000}
    base = json.loads(PostConfig.from_dict(cfg).to_json())
    assert "hpeel_tau" not in base and "hpeel_layers" not in base
    on = json.loads(PostConfig.from_dict(dict(cfg, hpeel_tau=0.5, hpeel_layers=1)).to_json())
    assert on["hpeel_tau"] == 0.5 and on["hpeel_layers"] == 1


def test_postprocess_applies_peel_after_the_tail():
    _, prob = _sheet(holes=False, thick=6.0)
    cfg = {"t_high": 0.5, "t_low": 0.3, "min_size": 50, "median_iter": 2, "lut_plug": True, "dust_after": 50}
    off = postprocess(prob, PostConfig.from_dict(cfg)).astype(bool)
    on = postprocess(prob, PostConfig.from_dict(dict(cfg, hpeel_tau=0.7, hpeel_layers=1))).astype(bool)
    peeled, _ = hpeel(off, prob, 0.7, 1)
    from nnunet_comparison.plug_lut import lut_plug
    from nnunet_comparison.sheet_postprocess import dust
    expected = dust(lut_plug(peeled.astype(np.uint8)).astype(np.uint8), 50).astype(bool)
    assert np.array_equal(on, expected)
    assert on.sum() <= off.sum() + int((on & ~off).sum())
