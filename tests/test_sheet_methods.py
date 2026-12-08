import numpy as np
import pytest

from nnunet_comparison.sheet_targets import medial_surface, pack, sheet_targets
from nnunet_comparison.sheet_postprocess import PostConfig, dust, hysteresis, plane_fill, plug6, postprocess


def _slab(shape=(40, 40, 40), z=20, thick=3):
    seg = np.zeros(shape, np.int16)
    seg[z:z + thick] = 1
    return seg


def test_medial_surface_is_thin_and_inside_sheet():
    seg = _slab(thick=4)
    ms = medial_surface(seg == 1)
    assert ms.any() and not (ms & (seg != 1)).any()
    assert ms.sum(0).max() <= 2  # at most two layers along the normal


def test_targets_shapes_ranges_and_normals():
    seg = _slab()
    seg[:, :, :5] = 2  # ignore band
    t = sheet_targets(seg)
    assert t["skeleton"].shape == seg.shape
    assert 0 <= t["distance"].min() and t["distance"].max() <= 1
    assert not t["skeleton"][seg == 2].any()
    nv = t["normal_valid"] > 0
    assert nv.any()
    n = t["normal"][:, nv]
    assert np.allclose(np.abs(n[0]).mean(), 1.0, atol=0.05)  # slab normal is the z axis
    assert not nv[seg == 2].any()


def test_targets_empty_patch():
    seg = np.zeros((16, 16, 16), np.int16)
    p = pack(seg)
    assert p.shape == (8, 16, 16, 16) and np.isfinite(p).all()
    assert p[1].sum() == 0 and p[4].sum() == 0


def test_hysteresis_and_dust():
    prob = np.zeros((20, 20, 20), np.float32)
    prob[5, 2:18, 2:18] = 0.4
    prob[5, 10, 10] = 0.9
    prob[15, 2:4, 2:4] = 0.4  # no seed
    m = hysteresis(prob, 0.8, 0.3)
    assert m[5].sum() == 16 * 16 and not m[15].any()
    assert not dust(m, 300).any() and dust(m, 100).sum() == 256


def test_plane_fill_closes_small_hole_without_leaving_sheet():
    seg = _slab(thick=1).astype(bool)
    seg[20, 18:21, 18:21] = False
    prob = seg.astype(np.float32)
    out = plane_fill(seg, prob, PostConfig(plane_fill=True, plane_tile=40))
    assert out[20, 18:21, 18:21].all()
    assert out.sum() == 40 * 40


def test_plug6_makes_diagonal_contact_face_connected():
    from scipy import ndimage as ndi
    m = np.zeros((6, 6, 6), bool)
    m[2, 2, 2] = m[3, 3, 2] = True
    out = plug6(m)
    lab, n = ndi.label(out)  # default structure = 6-connectivity
    assert n == 1 and out.sum() == 3


def test_postprocess_empty_and_idempotent():
    prob = np.zeros((16, 16, 16), np.float32)
    assert postprocess(prob, PostConfig()).sum() == 0
    prob[8] = 0.9
    cfg = PostConfig(min_size=10, plug6=True, fill3d=True)
    a = postprocess(prob, cfg)
    b = postprocess(a.astype(np.float32), cfg)
    assert (a == b).all() and a.dtype == np.uint8


# --- GPU (torch) targets must agree with the CPU reference -------------------------------
torch = pytest.importorskip("torch")


def _torch_targets(seg):
    from nnunet_comparison.sheet_targets_torch import sheet_targets as tt
    t = tt(torch.from_numpy(seg.astype(np.float32))[None, None])
    return {k: v[0].numpy() for k, v in t.items()}


def _cylinder_shell(shape=(48, 48, 48), r=14.0, thick=3.0):
    zz, yy, xx = np.indices(shape)
    rad = np.hypot(yy - shape[1] / 2, xx - shape[2] / 2)
    return (np.abs(rad - r) <= thick / 2).astype(np.int16)


def test_torch_targets_match_cpu_on_slab():
    seg = _slab()
    seg[:, :, :5] = 2
    ref, got = sheet_targets(seg), _torch_targets(seg)
    assert np.array_equal(ref["skeleton"] > 0, got["skeleton"][0] > 0)
    plain = _slab()  # without the ignore band every distance is axis-aligned, so the metrics agree
    assert np.allclose(sheet_targets(plain)["distance"], _torch_targets(plain)["distance"][0], atol=1e-6)
    nv = got["normal_valid"][0] > 0
    assert nv.any() and not nv[seg == 2].any()
    assert np.allclose(np.abs(got["normal"][0][nv]).mean(), 1.0, atol=0.05)
    dv_ref, dv_got = ref["distance_valid"] > 0, got["distance_valid"][0] > 0
    assert (dv_ref == dv_got).mean() > 0.97


def test_torch_targets_match_cpu_on_curved_sheet():
    seg = _cylinder_shell()
    ref, got = sheet_targets(seg), _torch_targets(seg)
    a, b = ref["skeleton"] > 0, got["skeleton"][0] > 0
    assert 2 * (a & b).sum() / (a.sum() + b.sum()) > 0.8
    assert np.abs(ref["distance"] - got["distance"][0]).mean() < 0.05
    both = (ref["normal_valid"] > 0) & (got["normal_valid"][0] > 0)
    assert both.sum() > 0.5 * (ref["normal_valid"] > 0).sum()
    cos2 = (ref["normal"][:, both] * got["normal"][:, both]).sum(0) ** 2
    assert cos2.mean() > 0.95


def test_torch_targets_empty_patch():
    got = _torch_targets(np.zeros((16, 16, 16), np.int16))
    assert got["skeleton"].sum() == 0 and got["normal_valid"].sum() == 0
    assert np.allclose(got["distance"], 1.0) and all(np.isfinite(v).all() for v in got.values())


def test_gpu_loss_trains_aux_heads_and_skips_them_in_eval():
    from nnunet_comparison.trainers.nnUNetTrainerSheet import N_AUX, N_SEG, _SheetGeoLossGPU
    seg = torch.from_numpy(_cylinder_shell((32, 32, 32), r=9.0).astype(np.float32))[None, None]
    base = lambda o, t: sum(x.float().mean() for x in o) * 0.0
    loss_fn = _SheetGeoLossGPU(base, (0.1, 0.5, 0.2))
    out = torch.randn(1, N_SEG + N_AUX, 32, 32, 32, requires_grad=True)
    low = torch.randn(1, N_SEG + N_AUX, 16, 16, 16, requires_grad=True)
    loss = loss_fn([out, low], [seg, seg[..., ::2, ::2, ::2]])
    loss.backward()
    assert torch.isfinite(loss) and loss > 0 and out.grad[:, N_SEG:].abs().sum() > 0
    assert set(loss_fn.last) == {"skel", "dist", "norm"}
    eval_loss = loss_fn([out[:, :N_SEG].detach()], [seg])  # eval mode: only seg channels
    assert float(eval_loss) == 0.0


def test_warmup_poly_schedule():
    from nnunet_comparison.trainers.nnUNetTrainerSheet import WarmupPolyLRScheduler
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-2)
    sch = WarmupPolyLRScheduler(opt, 1e-2, 100, warmup=10)
    lrs = []
    for epoch in range(100):
        sch.step(epoch)
        lrs.append(opt.param_groups[0]["lr"])
    assert abs(lrs[0] - 1e-3) < 1e-12 and abs(lrs[9] - 1e-2) < 1e-12 and abs(lrs[10] - 1e-2) < 1e-12
    assert all(a >= b for a, b in zip(lrs[9:], lrs[10:])) and 0 < lrs[-1] < 1e-3
