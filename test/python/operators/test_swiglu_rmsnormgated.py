# (c) 2026 Mario Sieg. <mario.sieg.64@gmail.com>

from __future__ import annotations

import torch
import torch.nn.functional as F

from magnetron import nn

from ..common import *

_TOLS: dict[dtype.DType, tuple[float, float]] = {
    dtype.float32: (1e-5, 1e-6),
    dtype.float16: (2e-3, 2e-3),
    dtype.bfloat16: (1.6e-2, 1e-2),
    dtype.float8_e4m3fn: (0.13, 0.03),
}


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
@pytest.mark.parametrize('dt', [dtype.float32, dtype.float16, dtype.bfloat16, dtype.float8_e4m3fn])
@pytest.mark.parametrize('shape', [(1,), (7,), (33, 17), (4, 5, 129)])
def test_swiglu_forward(device: str, dt: dtype.DType, shape: tuple[int, ...]) -> None:
    a = random_tensor(shape, dt, device) * 6.0
    b = random_tensor(shape, dt, device)
    r = a.swiglu(b)
    assert r.dtype == dt and r.shape == a.shape
    ref = F.silu(totorch(a).double()) * totorch(b).double()
    rtol, atol = _TOLS[dt]
    torch.testing.assert_close(totorch(r).double(), ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
def test_swiglu_broadcast_and_noncontiguous(device: str) -> None:
    a = random_tensor((6, 40), dtype.float32, device)
    b = random_tensor((40,), dtype.float32, device)
    torch.testing.assert_close(totorch(a.swiglu(b)), F.silu(totorch(a)) * totorch(b))
    at = random_tensor((40, 6), dtype.float32, device).T
    torch.testing.assert_close(totorch(at.swiglu(a)), F.silu(totorch(at)) * totorch(a))


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
def test_swiglu_backward(device: str) -> None:
    a = random_tensor((5, 40), dtype.float32, device) * 4.0
    b = random_tensor((5, 40), dtype.float32, device)
    up = random_tensor((5, 40), dtype.float32, device)
    ta, tb = totorch(a).double().requires_grad_(True), totorch(b).double().requires_grad_(True)
    a.requires_grad = b.requires_grad = True
    (a.swiglu(b) * up).sum().backward()
    (F.silu(ta) * tb * totorch(up).double()).sum().backward()
    torch.testing.assert_close(totorch(a.grad).double(), ta.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(totorch(b.grad).double(), tb.grad, rtol=1e-5, atol=1e-6)


def _rms_gated_ref(x: torch.Tensor, w: torch.Tensor | None, g: torch.Tensor, eps: float, off: float) -> torch.Tensor:
    x = x.double()
    h = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    if w is not None:
        h = h * (w.double() + off)
    return h * F.silu(g.double())


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
@pytest.mark.parametrize('dt', [dtype.float32, dtype.float16, dtype.bfloat16])
@pytest.mark.parametrize('shape', [(7,), (3, 128), (2, 4, 1500)])
@pytest.mark.parametrize('use_w,off', [(False, 0.0), (True, 0.0), (True, 1.0)])
def test_rms_norm_gated_forward(device: str, dt: dtype.DType, shape: tuple[int, ...], use_w: bool, off: float) -> None:
    x = random_tensor(shape, dt, device)
    g = random_tensor(shape, dt, device) * 4.0
    w = random_tensor((shape[-1],), dt, device) if use_w else None
    r = x.rms_norm(w, eps=1e-6, weight_offset=off, gate=g)
    assert r.dtype == dt and r.shape == x.shape
    ref = _rms_gated_ref(totorch(x), totorch(w) if w is not None else None, totorch(g), 1e-6, off)
    rtol, atol = _TOLS[dt]
    torch.testing.assert_close(totorch(r).double(), ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
@pytest.mark.parametrize('use_w', [False, True])
def test_rms_norm_gated_backward(device: str, use_w: bool) -> None:
    shape = (6, 33)
    x = random_tensor(shape, dtype.float32, device)
    g = random_tensor(shape, dtype.float32, device) * 3.0
    w = random_tensor((shape[-1],), dtype.float32, device) if use_w else None
    up = random_tensor(shape, dtype.float32, device)
    tx, tg = totorch(x).double().requires_grad_(True), totorch(g).double().requires_grad_(True)
    tw = totorch(w).double().requires_grad_(True) if w is not None else None
    x.requires_grad = g.requires_grad = True
    if w is not None:
        w.requires_grad = True
    (x.rms_norm(w, eps=1e-6, weight_offset=1.0, gate=g) * up).sum().backward()
    (_rms_gated_ref(tx, tw, tg, 1e-6, 1.0) * totorch(up).double()).sum().backward()
    torch.testing.assert_close(totorch(x.grad).double(), tx.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(totorch(g.grad).double(), tg.grad, rtol=1e-4, atol=1e-5)
    if w is not None:
        torch.testing.assert_close(totorch(w.grad).double(), tw.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
def test_rms_norm_gated_layer_matches_unfused(device: str) -> None:
    layer = nn.RMSNormGated(64, eps=1e-6, gamma_offset=1.0)
    x = random_tensor((4, 64), dtype.float32, device)
    g = random_tensor((4, 64), dtype.float32, device)
    unfused = x.rms_norm(layer.weight, eps=1e-6, weight_offset=1.0) * g.silu()
    torch.testing.assert_close(totorch(layer(x, g)), totorch(unfused), rtol=1e-6, atol=1e-6)


def test_rms_norm_gated_rejects_bad_gate() -> None:
    x = random_tensor((2, 8), dtype.float32)
    with pytest.raises(RuntimeError):
        x.rms_norm(gate=random_tensor((2, 4), dtype.float32))
    with pytest.raises(RuntimeError):
        x.rms_norm(gate=Tensor.zeros(2, 8, dtype=dtype.int32))
