# (c) 2026 Mario Sieg. <mario.sieg.64@gmail.com>

from __future__ import annotations

import torch

import magnetron.nn as nn

from ..common import *

# Last dims cover every kernel path: CUDA warp-per-row with 4/8/16/32 values per lane (<= 128/256/512/1024),
# block-per-row with 256/512/1024 threads, SIMD tails on the CPU.
_SHAPES = [
    (7,),
    (1, 1),
    (3, 33),
    (5, 128),
    (2, 3, 200),
    (4, 512),
    (3, 1000),
    (2, 1500),
    (3, 2560),
    (2, 4100),
    (300, 64),
]

_TOLS: dict[dtype.DType, tuple[float, float]] = {
    dtype.float32: (1e-5, 1e-5),
    dtype.float16: (2e-3, 2e-3),
    dtype.bfloat16: (1.6e-2, 1e-2),
    dtype.float8_e4m3fn: (0.13, 0.03),
}


def _reference(x: torch.Tensor, w: torch.Tensor | None, eps: float, off: float) -> torch.Tensor:
    h = x.double()
    h = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps)
    if w is not None:
        h = h * (off + w.double())
    return h


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
@pytest.mark.parametrize('dt', [dtype.float32, dtype.float16, dtype.bfloat16, dtype.float8_e4m3fn])
@pytest.mark.parametrize('shape', _SHAPES)
@pytest.mark.parametrize('weight,off', [(False, 0.0), (True, 0.0), (True, 1.0)])
def test_rms_norm_forward(device: str, dt: dtype.DType, shape: tuple[int, ...], weight: bool, off: float) -> None:
    x = random_tensor(shape, dt, device)
    w = random_tensor((shape[-1],), dt, device) if weight else None
    eps = 1e-6
    r = x.rms_norm(w, eps=eps, weight_offset=off)
    assert r.shape == x.shape
    assert r.dtype == dt
    ref = _reference(totorch(x).float(), totorch(w).float() if w is not None else None, eps, off)
    rtol, atol = _TOLS[dt]
    torch.testing.assert_close(totorch(r).double(), ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
def test_rms_norm_noncontiguous_and_mixed_weight_dtype(device: str) -> None:
    x = random_tensor((96, 40), dtype.bfloat16, device).T  # (40, 96), not contiguous
    w = random_tensor((96,), dtype.float32, device)  # cast to bfloat16 by the op
    r = x.rms_norm(w, eps=1e-5, weight_offset=1.0)
    assert r.dtype == dtype.bfloat16
    ref = _reference(totorch(x).float(), totorch(w).bfloat16().float(), 1e-5, 1.0)
    torch.testing.assert_close(totorch(r).double(), ref, rtol=1.6e-2, atol=1e-2)


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
@pytest.mark.parametrize('shape', [(5, 33), (2, 3, 128), (4, 1500)])
@pytest.mark.parametrize('weight,off', [(False, 0.0), (True, 0.0), (True, 1.0)])
def test_rms_norm_backward(device: str, shape: tuple[int, ...], weight: bool, off: float) -> None:
    eps = 1e-6
    x = random_tensor(shape, dtype.float32, device)
    up = random_tensor(shape, dtype.float32, device)
    tx = totorch(x).double().requires_grad_(True)
    x.requires_grad = True
    w = tw = None
    if weight:
        w = random_tensor((shape[-1],), dtype.float32, device)
        tw = totorch(w).double().requires_grad_(True)
        w.requires_grad = True
    (x.rms_norm(w, eps=eps, weight_offset=off) * up).sum().backward()
    (_reference(tx, tw, eps, off) * totorch(up).double()).sum().backward()
    torch.testing.assert_close(totorch(x.grad).double(), tx.grad, rtol=1e-4, atol=1e-5)
    if weight:
        torch.testing.assert_close(totorch(w.grad).double(), tw.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
@pytest.mark.parametrize('off', [0.0, 1.0])
def test_rms_norm_module_matches_reference(device: str, off: float) -> None:
    norm = nn.RMSNorm(256, eps=1e-6, gamma_offset=off, dtype=dtype.bfloat16)
    norm.weight.data = random_tensor((256,), dtype.bfloat16, device)
    x = random_tensor((3, 256), dtype.bfloat16, device)
    r = norm(x)
    ref = _reference(totorch(x).float(), totorch(norm.weight).float(), 1e-6, off)
    torch.testing.assert_close(totorch(r).double(), ref, rtol=1.6e-2, atol=1e-2)


def test_rms_norm_rejects_bad_inputs() -> None:
    x = random_tensor((2, 8), dtype.float32)
    with pytest.raises(RuntimeError):
        x.rms_norm(random_tensor((7,), dtype.float32))
    with pytest.raises(RuntimeError):
        x.rms_norm(eps=-1.0)
    with pytest.raises(RuntimeError):
        Tensor([[1, 2], [3, 4]], dtype=dtype.int32).rms_norm()
