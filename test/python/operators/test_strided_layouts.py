# (c) 2026 Mario Sieg. <mario.sieg.64@gmail.com>

from __future__ import annotations

import random
import zlib

import numpy as np
import torch

from ..common import *

_SHAPES: tuple[tuple[int, ...], ...] = (
    (7, 9),
    (100003,),
    (257, 263),
    (33, 65, 47),
    (64, 2049),
    (3, 1, 5000),
    (5, 129, 3, 41),
    (2, 3, 4, 5, 6),
)

_N_CASES = 6

_device = 'cpu'


@pytest.fixture(autouse=True, params=sorted(AVAILABLE_DEVICES))
def device(request: pytest.FixtureRequest) -> str:
    """Runs every test once per device. _view() allocates its tensors on the current one."""
    global _device
    _device = request.param
    return request.param


class _View:
    """A strided view into a flat base buffer, mirrored in magnetron and torch."""

    def __init__(self, base_mag: Tensor, base_torch: torch.Tensor, shape: tuple[int, ...], strides: list[int], offset: int) -> None:
        self.base_mag = base_mag
        self.base_torch = base_torch
        self.shape = shape
        self.mag = base_mag.strided_view(shape, tuple(strides), offset=offset)
        idx = np.full(shape, offset, dtype=np.int64)
        for d, (n, s) in enumerate(zip(shape, strides)):
            ax = [1] * len(shape)
            ax[d] = n
            idx = idx + (np.arange(n, dtype=np.int64) * s).reshape(ax)
        self.offsets = torch.from_numpy(idx)

    def gather(self) -> torch.Tensor:
        return self.base_torch[self.offsets]


def _random_layout(rng: random.Random, shape: tuple[int, ...], allow_expand: bool) -> tuple[list[int], int, int]:
    """Random strides for shape: memory order permutation, steps, flips and padding. Non-overlapping unless expanded."""
    rank = len(shape)
    order = list(range(rank))
    if rng.random() < 0.75:
        rng.shuffle(order)
    strides = [0] * rank
    acc = 1
    for d in reversed(order):
        step = rng.choice((1, 1, 2))
        sign = rng.choice((1, 1, -1))
        strides[d] = sign * step * acc
        acc *= shape[d] * step + rng.choice((0, 0, 1))
    if allow_expand:
        for d in range(rank):
            if shape[d] > 1 and rng.random() < 0.2:
                strides[d] = 0
    offset = sum((n - 1) * -s for n, s in zip(shape, strides) if s < 0)
    size = offset + sum((n - 1) * s for n, s in zip(shape, strides) if s > 0) + 1
    return strides, offset, size


def _random_values(n: int, dt: DType) -> torch.Tensor:
    if dt == DType.bool:
        return torch.rand(n) < 0.5
    if dt.is_integer():
        lo = 0 if dt.is_unsigned_integer() else -50
        return torch.randint(lo, 50, (n,)).to(totorch_dtype(dt))
    return (torch.rand(n, dtype=torch.float64) * 4.0 - 2.0).to(totorch_dtype(dt))


def _view(rng: random.Random, shape: tuple[int, ...], dt: DType, *, allow_expand: bool = False, contiguous: bool = False) -> _View:
    if contiguous:
        strides = [0] * len(shape)
        acc = 1
        for d in reversed(range(len(shape))):
            strides[d] = acc
            acc *= shape[d]
        offset, size = 0, max(acc, 1)
    else:
        strides, offset, size = _random_layout(rng, shape, allow_expand)
    base_torch = _random_values(size, dt)
    base_mag = Tensor(base_torch.tolist(), dtype=dt, device=_device)
    return _View(base_mag, base_torch, shape, strides, offset)


def _broadcast_shape_of(rng: random.Random, shape: tuple[int, ...]) -> tuple[int, ...]:
    """An input shape that broadcasts to shape: some leading dims dropped, some dims set to 1."""
    if rng.random() < 0.5:
        return shape
    drop = rng.randint(0, len(shape) - 1)
    return tuple(1 if rng.random() < 0.3 else n for n in shape[drop:])


def _cases(seed: int) -> list[tuple[random.Random, tuple[int, ...]]]:
    rng = random.Random(seed)
    return [(random.Random(rng.random()), rng.choice(_SHAPES)) for _ in range(_N_CASES)]


def _same(got: Tensor, expected: torch.Tensor, dt: DType) -> None:
    assert got.shape == tuple(expected.shape)
    if dt.is_integer() or dt == DType.bool:
        assert totorch(got).equal(expected)
    else:
        assert_close_mag_torch(got, expected, dt)


def _same_buffer(v: _View, expected_values: torch.Tensor, dt: DType) -> None:
    """In-place result: the whole base buffer must equal the original with the view's elements replaced."""
    expected = v.base_torch.clone()
    expected[v.offsets.flatten()] = expected_values.flatten().to(expected.dtype)
    _same(v.base_mag, expected, dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.f16, DType.bf16])
@pytest.mark.parametrize('op', ['neg', 'exp', 'sigmoid', 'tanh', 'abs'])
def test_unary_strided(op: str, dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        x = _view(rng, shape, dt, allow_expand=True)
        _same(getattr(x.mag, op)(), getattr(torch, op)(x.gather()), dt)


@pytest.mark.parametrize('dt', [DType.i8, DType.i32, DType.i64])
def test_unary_int_strided(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        x = _view(rng, shape, dt, allow_expand=True)
        _same(-x.mag, -x.gather(), dt)
        _same(x.mag.abs(), x.gather().abs(), dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.f16, DType.bf16, DType.i32, DType.u8, DType.i64])
@pytest.mark.parametrize('op', ['add', 'sub', 'mul'])
def test_binary_strided_broadcast(op: str, dt: DType, request: pytest.FixtureRequest) -> None:
    fn = {'add': lambda a, b: a + b, 'sub': lambda a, b: a - b, 'mul': lambda a, b: a * b}[op]
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        x = _view(rng, shape, dt, allow_expand=True)
        y = _view(rng, _broadcast_shape_of(rng, shape), dt, allow_expand=True)
        _same(fn(x.mag, y.mag), fn(x.gather(), y.gather()), dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.i16])
def test_compare_strided(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        x = _view(rng, shape, dt, allow_expand=True)
        y = _view(rng, _broadcast_shape_of(rng, shape), dt, allow_expand=True)
        _same(x.mag < y.mag, x.gather() < y.gather(), DType.bool)
        _same(x.mag == y.mag, x.gather() == y.gather(), DType.bool)


@pytest.mark.parametrize('dt', [DType.f32, DType.bf16, DType.i32, DType.u8])
def test_where_strided(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        c = _view(rng, _broadcast_shape_of(rng, shape), DType.bool, allow_expand=True)
        x = _view(rng, shape, dt, allow_expand=True)
        y = _view(rng, _broadcast_shape_of(rng, shape), dt, allow_expand=True)
        _same(Tensor.where(c.mag, x.mag, y.mag), torch.where(c.gather(), x.gather(), y.gather()), dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.f16, DType.i32])
def test_clamp_strided(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        x = _view(rng, shape, dt, allow_expand=True)
        lo = _view(rng, _broadcast_shape_of(rng, shape), dt, allow_expand=True)
        hi_shape = _broadcast_shape_of(rng, shape)
        hi = _view(rng, hi_shape, dt, allow_expand=True)
        _same(x.mag.clamp(lo.mag, hi.mag), torch.minimum(torch.maximum(x.gather(), lo.gather()), hi.gather()), dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.bf16])
def test_lerp_strided(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        s = _view(rng, shape, dt, allow_expand=True)
        e = _view(rng, _broadcast_shape_of(rng, shape), dt, allow_expand=True)
        w = rng.uniform(-0.5, 1.5)
        _same(s.mag.lerp(e.mag, w), torch.lerp(s.gather(), e.gather(), w), dt)


@pytest.mark.parametrize('src,dst', [(DType.f32, DType.f16), (DType.bf16, DType.f32), (DType.i32, DType.f32), (DType.u8, DType.i64)])
def test_cast_strided(src: DType, dst: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        x = _view(rng, shape, src, allow_expand=True)
        _same(x.mag.cast(dst), x.gather().to(totorch_dtype(dst)), dst)


@pytest.mark.parametrize('dt', [DType.f32, DType.f16, DType.u8, DType.i64])
def test_contiguous_strided(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        x = _view(rng, shape, dt, allow_expand=True)
        _same(x.mag.contiguous(), x.gather(), dt)


# In-place ops: the output itself is a strided view.


@pytest.mark.parametrize('dt', [DType.f32, DType.bf16, DType.i32, DType.u8])
def test_inplace_add_strided_out(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        r = _view(rng, shape, dt)
        y = _view(rng, _broadcast_shape_of(rng, shape), dt, allow_expand=True)
        expected = r.gather() + y.gather()
        r.mag.add_(y.mag)
        _same_buffer(r, expected, dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.f16])
def test_inplace_unary_strided_out(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        r = _view(rng, shape, dt)
        expected = torch.exp(r.gather())
        r.mag.exp_()
        _same_buffer(r, expected, dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.i64, DType.u8])
def test_inplace_copy_strided_out(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        r = _view(rng, shape, dt)
        x = _view(rng, shape, dt, allow_expand=True)  # copy_ needs equal shapes, expanded strides are fine.
        expected = x.gather()
        r.mag.copy_(x.mag)
        _same_buffer(r, expected, dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.i16])
def test_inplace_fill_strided_out(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        r = _view(rng, shape, dt)
        r.mag.fill_(7)
        _same_buffer(r, torch.full(shape, 7, dtype=totorch_dtype(dt)), dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.i32])
def test_inplace_masked_fill_strided_out(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        r = _view(rng, shape, dt)
        m = _view(rng, _broadcast_shape_of(rng, shape), DType.bool, allow_expand=True)
        expected = r.gather().masked_fill(m.gather(), 3)
        r.mag.masked_fill_(m.mag, 3)
        _same_buffer(r, expected, dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.i32])
def test_inplace_tril_strided_out(dt: DType, request: pytest.FixtureRequest) -> None:
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        if len(shape) < 2:
            continue
        r = _view(rng, shape, dt)
        diag = rng.randint(-3, 3)
        expected = torch.tril(r.gather(), diag)
        r.mag.tril_(diag)
        _same_buffer(r, expected, dt)


@pytest.mark.parametrize('dt', [DType.f32, DType.bf16])
def test_uniform_strided_out_matches_contiguous(dt: DType, request: pytest.FixtureRequest) -> None:
    # Float RNG is counter based: element i gets the same value for any layout of the output.
    for rng, shape in _cases(zlib.crc32(request.node.nodeid.encode())):
        dense = _view(rng, shape, dt, contiguous=True)
        r = _view(rng, shape, dt)
        context.manual_seed(1234)
        dense.mag.uniform_(-1.0, 1.0)
        context.manual_seed(1234)
        r.mag.uniform_(-1.0, 1.0)
        _same_buffer(r, totorch(dense.mag), dt)
