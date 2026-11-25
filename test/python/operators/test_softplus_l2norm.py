# (c) 2026 Mario Sieg. <mario.sieg.64@gmail.com>

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..common import *

_TOLS: dict[dtype.DType, tuple[float, float]] = {
    dtype.float32: (1e-5, 1e-6),
    dtype.float16: (2e-3, 2e-3),
    dtype.bfloat16: (1.6e-2, 1e-2),
    dtype.float8_e4m3fn: (0.13, 0.03),
}

# Both tails (exp(-|x|) underflows, log(1 + e) would round to 0 for x << 0), around 0, and the specials.
_SPECIAL = [-100.0, -30.0, -17.0, -5.0, -1e-3, 0.0, 1e-3, 0.5, 5.0, 17.0, 30.0, 100.0, math.inf, -math.inf, math.nan]


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
@pytest.mark.parametrize('dt', [dtype.float32, dtype.float16, dtype.bfloat16, dtype.float8_e4m3fn])
@pytest.mark.parametrize('shape', [(1,), (7,), (33, 17), (4, 5, 129)])
def test_softplus_forward(device: str, dt: dtype.DType, shape: tuple[int, ...]) -> None:
    x = random_tensor(shape, dt, device) * 8.0
    r = x.softplus()
    assert r.dtype == dt and r.shape == x.shape
    ref = F.softplus(totorch(x).double(), threshold=1e9)  # exact log(1 + e^x), no linear cutoff
    rtol, atol = _TOLS[dt]
    torch.testing.assert_close(totorch(r).double(), ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
def test_softplus_tails_and_specials(device: str) -> None:
    x = Tensor(_SPECIAL * 3, dtype=dtype.float32, device=device)  # Long enough for the SIMD body, not only the tail loop
    got = totorch(x.softplus()).double()
    ref = F.softplus(torch.tensor(_SPECIAL * 3, dtype=torch.float64), threshold=1e9)
    # Relative accuracy for tiny outputs too, atol only covers fp32 denormals (softplus(-100) ~ 4e-44) that the GPU flushes to 0
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-37, equal_nan=True)


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
def test_softplus_inplace_and_backward(device: str) -> None:
    x = random_tensor((5, 40), dtype.float32, device) * 6.0
    y = x.clone()
    y.softplus_()
    torch.testing.assert_close(totorch(y), totorch(x.softplus()))
    up = random_tensor((5, 40), dtype.float32, device)
    tx = totorch(x).double().requires_grad_(True)
    x.requires_grad = True
    (x.softplus() * up).sum().backward()
    (F.softplus(tx, threshold=1e9) * totorch(up).double()).sum().backward()
    torch.testing.assert_close(totorch(x.grad).double(), tx.grad, rtol=1e-5, atol=1e-6)


def _l2_ref(x: torch.Tensor, dim: int, eps: float) -> torch.Tensor:
    x = x.double()
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True) + eps)


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
@pytest.mark.parametrize('dt', [dtype.float32, dtype.float16, dtype.bfloat16])
@pytest.mark.parametrize('shape,dim', [((7,), -1), ((3, 128), -1), ((2, 4, 1500), -1), ((6, 5), 0), ((3, 9, 4), 1)])
def test_l2_norm_forward(device: str, dt: dtype.DType, shape: tuple[int, ...], dim: int) -> None:
    x = random_tensor(shape, dt, device)
    r = x.l2_norm(dim=dim, eps=1e-6)
    assert r.dtype == dt and r.shape == x.shape
    rtol, atol = _TOLS[dt]
    torch.testing.assert_close(totorch(r).double(), _l2_ref(totorch(x).float(), dim, 1e-6), rtol=rtol, atol=atol)


@pytest.mark.parametrize('device', AVAILABLE_DEVICES)
@pytest.mark.parametrize('shape,dim', [((5, 33), -1), ((2, 3, 128), -1), ((6, 5), 0)])
def test_l2_norm_backward(device: str, shape: tuple[int, ...], dim: int) -> None:
    x = random_tensor(shape, dtype.float32, device)
    up = random_tensor(shape, dtype.float32, device)
    tx = totorch(x).double().requires_grad_(True)
    x.requires_grad = True
    (x.l2_norm(dim=dim) * up).sum().backward()
    (_l2_ref(tx, dim, 1e-6) * totorch(up).double()).sum().backward()
    torch.testing.assert_close(totorch(x.grad).double(), tx.grad, rtol=1e-4, atol=1e-5)


def test_l2_norm_rejects_bad_inputs() -> None:
    x = random_tensor((2, 8), dtype.float32)
    with pytest.raises(RuntimeError):
        x.l2_norm(dim=2)
    with pytest.raises(RuntimeError):
        x.l2_norm(eps=-1.0)
