"""tools/make_minfix_labels.py: sheet-wise hole filling fills holes and cavities inside a sheet, never joins two sheets
(unlike one global closing), and leaves ignored voxels ignored."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

cc3d = pytest.importorskip("cc3d")

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_minfix_labels", REPO / "tools" / "make_minfix_labels.py")
mml = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mml)


def _two_sheets(gap=1):
    """Two parallel 2-voxel sheets `gap` background voxels apart; the first has a pinhole."""
    gt = np.zeros((24, 24, 24), np.uint8)
    gt[4:20, 4:20, 8:10] = 1
    gt[4:20, 4:20, 10 + gap:12 + gap] = 1
    gt[11, 11, 8:10] = 0                       # pinhole through sheet 1
    return gt


def _n_sheets(v):
    return int(cc3d.connected_components(v == 1, connectivity=6, return_N=True)[1])


def test_fills_the_pinhole_without_joining_the_sheets():
    gt = _two_sheets(gap=1)
    out, n_close, _ = mml.minfix(gt)
    assert out[11, 11, 8] == 1 and out[11, 11, 9] == 1
    assert n_close > 0
    assert _n_sheets(gt) == _n_sheets(out) == 2
    glob = ndi.binary_closing(gt == 1, np.ones((3, 3, 3), bool), iterations=1) | (gt == 1)
    assert int(cc3d.connected_components(glob, connectivity=6, return_N=True)[1]) == 1   # the global closing joins them


def test_only_adds_surface_and_keeps_ignored_voxels():
    gt = _two_sheets(gap=3)
    gt[0:3] = 2
    gt[11, 11, 8] = 2                          # an ignored voxel inside the hole stays ignored
    out, _, _ = mml.minfix(gt)
    assert np.array_equal(out == 2, gt == 2)
    assert not ((gt == 1) & (out != 1)).any()


def test_fills_enclosed_cavities():
    gt = np.zeros((16, 16, 16), np.uint8)
    gt[3:13, 3:13, 3:13] = 1
    gt[7, 7, 7] = 0
    out, _, n_fill = mml.minfix(gt)
    assert out[7, 7, 7] == 1 and n_fill + int(out.sum() - gt.sum()) >= 1


def test_empty_and_unchanged_cases():
    gt = np.zeros((8, 8, 8), np.uint8)
    out, a, b = mml.minfix(gt)
    assert not out.any() and a == b == 0
    flat = np.zeros((10, 10, 10), np.uint8)
    flat[2:8, 2:8, 4] = 1
    out, a, b = mml.minfix(flat)
    assert np.array_equal(out, flat) and a == b == 0
