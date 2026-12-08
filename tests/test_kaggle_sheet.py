"""Kaggle packaging helpers and the post-processing options added for the final model."""
import argparse
import json
import zipfile

import numpy as np
import pytest
import scipy.ndimage as ndi
import tifffile

from nnunet_comparison.kaggle_sheet_inference import make_archive
from nnunet_comparison.kaggle_sheet_inference import test_records as read_test_records
from nnunet_comparison.sheet_postprocess import PostConfig, dust, majority3, postprocess


def _competition(tmp_path, ids, shape=(8, 9, 10)):
    root = tmp_path / "competition"
    (root / "test_images").mkdir(parents=True)
    (root / "test.csv").write_text("id\n" + "\n".join(ids) + "\n")
    for i in ids:
        tifffile.imwrite(root / "test_images" / f"{i}.tif", np.zeros(shape, np.uint8))
    return root / "test.csv"


def test_records_reject_mismatch(tmp_path):
    manifest = _competition(tmp_path, ["1", "2"])
    assert [r[0] for r in read_test_records(manifest)] == ["1", "2"]
    (manifest.parent / "test_images" / "3.tif").write_bytes(b"x")
    with pytest.raises(ValueError):
        read_test_records(manifest)


def test_archive_checks_masks(tmp_path):
    manifest = _competition(tmp_path, ["7", "8"])
    masks = tmp_path / "masks"
    masks.mkdir()
    for i in ("7", "8"):
        tifffile.imwrite(masks / f"{i}.tif", np.ones((8, 9, 10), np.uint8))
    (masks / "shard0.json").write_text(json.dumps([{"id": "7", "seconds": 1.0, "mirror": True, "empty_fallback": False},
                                                   {"id": "8", "seconds": 2.0, "mirror": False, "empty_fallback": False}]))
    out = tmp_path / "out"
    out.mkdir()
    make_archive(argparse.Namespace(manifest=manifest, masks=masks, out=out))
    with zipfile.ZipFile(out / "submission.zip") as z:
        assert sorted(z.namelist()) == ["7.tif", "8.tif"]
    summary = json.loads((out / "inference.json").read_text())
    assert summary["cases"] == 2 and summary["mirror_cases"] == 1
    # a wrong-shaped mask is refused
    tifffile.imwrite(masks / "8.tif", np.ones((8, 9, 11), np.uint8))
    out2 = tmp_path / "out2"
    out2.mkdir()
    with pytest.raises(RuntimeError):
        make_archive(argparse.Namespace(manifest=manifest, masks=masks, out=out2))


def test_majority3_matches_scipy_median():
    rng = np.random.default_rng(1)
    m = rng.random((20, 21, 22)) > 0.5
    assert np.array_equal(majority3(m), ndi.median_filter(m.astype(np.uint8), size=3) > 0)


def test_dust_connectivity():
    m = np.zeros((6, 6, 6), bool)
    m[1, 1, 1] = m[2, 2, 2] = True          # corner-touching pair: one 26-component of 2, two 6-components of 1
    assert dust(m, 2, 26).sum() == 2
    assert dust(m, 2, 6).sum() == 0


def test_config_keys_backward_compatible():
    old = json.loads(PostConfig().to_json())
    assert "median_iter" not in old and "dust_conn" not in old and "thicken_p" not in old
    new = json.loads(PostConfig(median_iter=6, dust_conn=6).to_json())
    assert new["median_iter"] == 6 and new["dust_conn"] == 6


def test_postprocess_majority_removes_pinhole():
    prob = np.zeros((24, 24, 24), np.float32)
    prob[10:14, 2:22, 2:22] = 0.9            # 4-voxel-thick slab
    prob[10:14, 12, 12] = 0.0                # one-voxel pinhole through it (a tunnel)
    plain = postprocess(prob, PostConfig(t_high=0.5, t_low=0.3, min_size=10, median_iter=0))
    smooth = postprocess(prob, PostConfig(t_high=0.5, t_low=0.3, min_size=10, median_iter=1))
    assert plain[11, 12, 12] == 0 and smooth[11, 12, 12] == 1


def test_lut_plug_removes_diagonal_contacts_add_only():
    from nnunet_comparison.plug_lut import LUT_ARR, OFFS, lut_plug
    m = np.zeros((6, 6, 6), bool)
    m[2, 2, 2] = m[3, 3, 3] = True            # corner-only contact: two 6-components, one 26-component
    out = lut_plug(m)
    assert out[m].all() and out.sum() > m.sum()               # only adds voxels
    labels, n = ndi.label(out, ndi.generate_binary_structure(3, 1))
    assert n == 1                                              # now face-connected
    code = np.zeros((5, 5, 5), np.uint8)                       # no critical window remains
    for j, (dz, dy, dx) in enumerate(OFFS):
        code |= out[dz:dz + 5, dy:dy + 5, dx:dx + 5].astype(np.uint8) << j
    assert (LUT_ARR[code] == code).all()
    cfg = PostConfig(t_high=0.5, t_low=0.3, min_size=1, lut_plug=True, dust_after=3)
    assert json.loads(cfg.to_json())["lut_plug"] is True
    assert "lut_plug" not in json.loads(PostConfig().to_json())


def test_close_sheets_fills_hole_without_merging():
    from nnunet_comparison.sheet_postprocess import close_sheets
    m = np.zeros((30, 30, 30), bool)
    m[10:12, 3:27, 3:27] = True                 # sheet A, 2 voxels thick
    m[10:12, 14:16, 14:16] = False              # a 2x2 hole through it (a ball of r 3.25 cannot pass)
    m[16:18, 3:27, 3:27] = True                 # sheet B, 4 voxels below A (gap 4 < 2*3.25)
    out = close_sheets(m, 3.25)
    assert out[m].all()                                          # union with the input
    assert out[10:12, 14:16, 14:16].all()                        # hole closed
    assert not out[12:16].any()                                  # gap between the sheets untouched
    import cc3d
    assert cc3d.connected_components(out, connectivity=26).max() == 2


def test_compare_configs_reports_paired_stats():
    from nnunet_comparison.compare_configs import compare
    a = {str(i): {"composite": 0.5} for i in range(5)}
    b = {str(i): {"composite": 0.5 + (0.1 if i == 0 else 0.001)} for i in range(5)}
    r = compare(a, b)
    assert r["volumes"] == 5 and r["b_better"] == 5 and r["largest"][0] == "0"
    assert abs(r["mean_diff_without_largest"] - 0.001) < 1e-9


def test_close_sheets_guard_skips_sheets_without_tunnels():
    from nnunet_comparison.sheet_postprocess import close_sheets
    m = np.zeros((30, 30, 30), bool)
    m[10:12, 3:27, 3:27] = True
    m[10:12, 14:16, 14:16] = False              # hole -> one tunnel: guarded closing fills it
    m[20:22, 3:27, 3:27] = True                 # solid sheet with a notch (concavity), no tunnel
    m[20:22, 3:6, 12:15] = False
    out = close_sheets(m, 3.25, guard=True)
    assert out[10:12, 14:16, 14:16].all()
    assert not out[20:22, 3:6, 12:15].any()     # untouched: that sheet had no tunnel


def test_robust_accept_rejects_gains_resting_on_one_volume():
    from nnunet_comparison.tune_postprocess import paired, robust_accept

    def scores(vals):
        return {str(i): {"composite": v} for i, v in enumerate(vals)}

    base = scores([0.60] * 10)
    lumpy = scores([0.59] * 9 + [0.80])          # +0.011 mean, 1 better / 9 worse, -0.010 without the largest
    broad = scores([0.605] * 7 + [0.598] * 3)    # small but broad gain
    p = paired(base, lumpy)
    assert p["better"] == 1 and p["worse"] == 9 and p["mean"] > 0.01 and p["without_largest"] < 0
    assert not robust_accept(p, 0.001)
    q = paired(base, broad)
    assert q["better"] == 7 and robust_accept(q, 0.001)
    assert not robust_accept(paired(base, scores([0.6004] * 10)), 0.001)   # below the minimum gain


def test_topo_levels_fill_a_tunnel_only_in_its_octant():
    prob = np.zeros((40, 40, 40), np.float32)
    prob[10:13] = 1.0                       # a 3-voxel sheet inside the z < 20 octants
    prob[10:13, 5, 5] = 0.0                 # a one-voxel tunnel through it, in the (0, 0, 0) octant
    base = postprocess(prob, PostConfig(t_high=0.5, t_low=0.5, min_size=0))
    cfg = PostConfig(t_high=0.5, t_low=0.5, min_size=0, topo_levels=(1,))
    out = postprocess(prob, cfg)
    assert base[11, 5, 5] == 0 and out[11, 5, 5] == 1
    assert int(out.sum()) == int(base.sum()) + 3
    assert PostConfig.from_dict(json.loads(cfg.to_json())) == cfg
    plain = PostConfig(t_high=0.5, t_low=0.3, min_size=2000, median_iter=9, lut_plug=True, dust_after=2000)
    assert "topo_levels" not in plain.to_json()   # old cache keys stay valid


def test_fused_probability_matches_fuse_probs_in_both_modes(tmp_path):
    from nnunet_comparison.fuse_probs import fuse
    from nnunet_comparison.kaggle_sheet_inference import fused_probability

    class FakePredictor:      # stands in for nnUNetPredictor: returns (segmentation, class probabilities)
        def __init__(self, fg):
            self.fg = fg

        def predict_single_npy_array(self, *args):
            return None, np.stack([1 - self.fg, self.fg])

    p1 = np.array([[[0.9, 0.2], [0.5, 0.999]]], np.float32); p2 = np.array([[[0.6, 0.7], [0.5, 0.01]]], np.float32)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    np.save(a / "1.npy", p1.astype(np.float16)); np.save(b / "1.npy", p2.astype(np.float16))
    models = [(FakePredictor(p1), 0.4), (FakePredictor(p2), 0.6)]
    for mode in ("prob", "logit"):
        fuse([(a, 0.4), (b, 0.6)], tmp_path / mode, mode=mode)
        ref = np.load(tmp_path / mode / "1.npy").astype(np.float32)
        got = fused_probability(models, np.zeros((1, 2, 2), np.float32), mode)
        assert np.allclose(got, ref, atol=1e-3), mode
