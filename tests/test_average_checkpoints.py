import pytest
import torch

from nnunet_comparison.average_checkpoints import average


def _ck(path, scale, epoch, extra_key=False, shape=(2, 3)):
    sd = {"conv.weight": torch.full(shape, float(scale), dtype=torch.float32),
          "norm.bias": torch.full((3,), float(scale), dtype=torch.float16),
          "steps": torch.tensor(epoch, dtype=torch.int64)}
    if extra_key:
        sd["extra"] = torch.zeros(1)
    torch.save({"network_weights": sd, "optimizer_state": {"m": 1}, "grad_scaler_state": {"s": 2},
                "trainer_name": "nnUNetTrainerSheetSSL", "init_args": {"configuration": "3d_fullres"},
                "current_epoch": epoch, "inference_allowed_mirroring_axes": (0, 1, 2)}, path)
    return path


def test_equal_weights_average_and_metadata(tmp_path):
    a, b = _ck(tmp_path / "a.pth", 1, 100), _ck(tmp_path / "b.pth", 3, 200)
    out = average([a, b])
    w = out["network_weights"]
    assert torch.allclose(w["conv.weight"], torch.full((2, 3), 2.0)) and w["conv.weight"].dtype == torch.float32
    assert w["norm.bias"].dtype == torch.float16 and torch.allclose(w["norm.bias"].float(), torch.full((3,), 2.0))
    assert int(w["steps"]) == 200                       # non-float buffers come from the last checkpoint
    assert out["current_epoch"] == 200 and out["init_args"]["configuration"] == "3d_fullres"
    assert "optimizer_state" not in out and "grad_scaler_state" not in out
    assert out["averaged_from"] == ["a.pth", "b.pth"]


def test_weighted_interpolation(tmp_path):
    a, b = _ck(tmp_path / "a.pth", 0, 1), _ck(tmp_path / "b.pth", 4, 2)
    out = average([a, b], [3, 1])
    assert torch.allclose(out["network_weights"]["conv.weight"], torch.full((2, 3), 1.0))


def test_mismatches_are_rejected(tmp_path):
    a = _ck(tmp_path / "a.pth", 1, 1)
    with pytest.raises(ValueError, match="names differ"):
        average([a, _ck(tmp_path / "b.pth", 1, 2, extra_key=True)])
    with pytest.raises(ValueError, match="shape"):
        average([a, _ck(tmp_path / "c.pth", 1, 3, shape=(3, 2))])
    with pytest.raises(ValueError):
        average([a])
