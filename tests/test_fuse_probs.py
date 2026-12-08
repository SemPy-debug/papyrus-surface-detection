import numpy as np
import pytest

from nnunet_comparison.fuse_probs import fuse


def test_weighted_mean_over_common_ids(tmp_path):
    a, b, out = tmp_path / "a", tmp_path / "b", tmp_path / "out"
    a.mkdir(); b.mkdir()
    np.save(a / "1.npy", np.full((2, 2, 2), 0.2, np.float16)); (a / "1.json").write_text("{}")
    np.save(b / "1.npy", np.full((2, 2, 2), 0.8, np.float16))
    np.save(a / "2.npy", np.zeros((2, 2, 2), np.float16))          # only in a: skipped
    ids = fuse([(a, 3.0), (b, 1.0)], out)
    assert ids == ["1"] and (out / "1.json").exists()
    v = np.load(out / "1.npy")
    assert v.dtype == np.float16 and np.allclose(v.astype(np.float32), 0.35, atol=1e-3)


def test_shape_mismatch(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    np.save(a / "1.npy", np.zeros((2, 2, 2), np.float16)); np.save(b / "1.npy", np.zeros((3, 2, 2), np.float16))
    with pytest.raises(ValueError, match="shape"):
        fuse([(a, 1), (b, 1)], tmp_path / "o")


def test_logit_mean_is_the_weighted_geometric_mean_of_odds(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    np.save(a / "1.npy", np.array([0.9, 0.5, 1.0], np.float16)); np.save(b / "1.npy", np.array([0.6, 0.5, 1.0], np.float16))
    fuse([(a, 3.0), (b, 1.0)], tmp_path / "o", mode="logit")
    v = np.load(tmp_path / "o" / "1.npy").astype(np.float32)
    odds = (0.9 / 0.1) ** 0.75 * (0.6 / 0.4) ** 0.25
    assert np.isclose(v[0], odds / (1 + odds), atol=1e-3) and np.isclose(v[1], 0.5, atol=1e-3)
    assert np.isfinite(v).all() and v[2] > 0.999                     # a certain voxel stays certain (clipped, finite)
    with pytest.raises(ValueError, match="mode"):
        fuse([(a, 1.0)], tmp_path / "x", mode="median")
