# (c) 2026 Mario Sieg. <mario.sieg.64@gmail.com>

from .common import *


def test_tensor_creation() -> None:
    tensor = Tensor.empty(1, 2, 3, 4, 5, 6)
    assert tensor.shape == (1, 2, 3, 4, 5, 6)
    assert tensor.numel == (1 * 2 * 3 * 4 * 5 * 6)
    assert tensor.numbytes == 4 * (1 * 2 * 3 * 4 * 5 * 6)
    assert tensor.data_ptr != 0
    assert tensor.is_contiguous is True
    assert tensor.dtype == DType.f32


_NP_DTYPES = tuple(sorted(NUMPY_DTYPE_MAP, key=lambda d: d.name))


@pytest.mark.parametrize('dt', _NP_DTYPES, ids=[d.name for d in _NP_DTYPES])
def test_tensor_numpy_roundtrip(dt: DType) -> None:
    np_dt = tonumpy_dtype(dt)
    for shape in BASE_TEST_SHAPES:
        if dt == DType.bool:
            a = np.asarray(np.random.uniform(0, 1, size=shape) > 0.5)
        elif dt.is_integer():
            a = np.random.randint(0 if dt.is_unsigned_integer() else -100, 100, size=shape).astype(np_dt)
        else:
            a = np.random.uniform(-100, 100, size=shape).astype(np_dt)
        t = Tensor(a)
        assert t.dtype == dt
        assert t.shape == shape
        assert t.numel == a.size
        back = t.numpy()
        assert back.dtype == np_dt
        np.testing.assert_array_equal(back, a)
        assert t.tolist() == a.tolist()
        torch.testing.assert_close(totorch(t), torch.from_numpy(a.copy()), rtol=0, atol=0)


def test_numbytes_is_the_extent_not_the_storage() -> None:
    # numbytes is numel*itemsize, so it shrinks with a view; storage_numbytes is the buffer the
    # view shares with its base and does not. Conflating the two makes a view's transfer, copy or
    # bounds check reach past the end of the tensor.
    base = Tensor.empty(64, dtype=DType.u8)
    assert base.numbytes == 64
    assert base.storage_numbytes == 64

    v = base.view_slice(0, 32, 16, 1)
    assert v.numbytes == 16
    assert v.storage_numbytes == 64
    assert v.data_ptr == base.data_ptr + 32

    f32 = Tensor.empty(8, dtype=DType.f32)
    assert f32.numbytes == 32
    assert f32.view(2, 4).numbytes == 32, 'a reshape spans the same bytes'


@pytest.mark.parametrize('factory', ['empty', 'zeros', 'ones', 'uniform', 'normal'])
def test_factory_rejects_unknown_kwargs(factory: str) -> None:
    with pytest.raises(TypeError, match='unexpected keyword argument'):
        getattr(Tensor, factory)(4, dytpe=DType.f32)


@pytest.mark.parametrize('factory', ['empty', 'zeros', 'ones', 'uniform', 'normal', 'bernoulli'])
def test_factory_accepts_shape_kwarg(factory: str) -> None:
    assert getattr(Tensor, factory)(shape=(3, 5)).shape == (3, 5)
    assert getattr(Tensor, factory)(shape=7).shape == (7,)
    with pytest.raises(TypeError, match='both positionally'):
        getattr(Tensor, factory)(3, shape=(3,))


def test_full_accepts_shape_kwarg() -> None:
    t = Tensor.full(shape=(2, 3), fill_value=1.5)
    assert t.shape == (2, 3)
    assert t.tolist() == [[1.5] * 3] * 2


def test_like_factories_reject_unknown_kwargs() -> None:
    x = Tensor.zeros(2, 3)
    with pytest.raises(TypeError, match='unexpected keyword argument'):
        Tensor.zeros_like(x, dtype=DType.i32)
    with pytest.raises(TypeError, match='unexpected keyword argument'):
        Tensor(1.0, dtpye=DType.f32)


_UNIFORM_INT_DTYPES = tuple(sorted(DType.integer, key=lambda d: d.name))


@pytest.mark.parametrize('dt', _UNIFORM_INT_DTYPES, ids=[d.name for d in _UNIFORM_INT_DTYPES])
def test_uniform_integer_high_is_exclusive(dt: DType) -> None:
    t = Tensor.uniform(20000, low=0, high=3, dtype=dt)
    assert set(t.tolist()) == {0, 1, 2}
    t = Tensor.uniform(1000, low=5, high=6, dtype=dt)
    assert set(t.tolist()) == {5}
    t = Tensor.zeros(20000, dtype=dt)
    t.uniform_(low=0, high=3)
    assert set(t.tolist()) == {0, 1, 2}
    t = Tensor.uniform(20000, low=0.0, high=2.5, dtype=dt)  # float bounds: integers in [0.0, 2.5)
    assert set(t.tolist()) == {0, 1, 2}


def test_uniform_integer_empty_range_raises() -> None:
    with pytest.raises(Exception):
        Tensor.uniform(4, low=0.2, high=0.9, dtype=DType.i64)
