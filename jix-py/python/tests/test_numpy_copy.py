"""
Tests for the `copy=` argument of `jix.Array.numpy()`.

`copy=True` (the default) always copies. `copy=None` returns a read-only view of the data of a
plain array that is not mutable, and copies anything else. `copy=False` is like `None`, but
raises when no view is possible.
"""

import gc

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests_util import shape_strategy, sub_range_strategy

import jix


def assert_view_of(res, a):
    assert res.base is a
    assert not res.flags.writeable


def assert_copy(res, a):
    assert res.base is not a
    assert res.flags.writeable


def test_default_copies():
    p = jix.compact(np.arange(12, dtype=np.int32).reshape(3, 4)).plain()
    for res in [p.numpy(), p.numpy(copy=True), p[1:3]]:
        assert_copy(res, p)


@pytest.mark.parametrize("copy", [None, False])
def test_plain_is_viewed(copy):
    np_a = np.arange(12, dtype=np.int32).reshape(3, 4)
    p = jix.compact(np_a).plain()
    res = p.numpy(copy=copy)
    assert_view_of(res, p)
    np.testing.assert_array_equal(res, np_a)
    assert np.shares_memory(res, p.numpy(copy=copy))
    with pytest.raises(ValueError):
        res[0, 0] = 1


@pytest.mark.parametrize("copy", [None, False])
@pytest.mark.parametrize(
    "index",
    [None, 1, -1, slice(1, 3), (slice(None), 2), (1, slice(1, 3)), (..., 3), (2, 3), (slice(1, 1), 0)],
)
def test_plain_view_index(copy, index):
    np_a = np.arange(24, dtype=np.float64).reshape(4, 6)
    p = jix.compact(np_a).plain()
    res = p.numpy(index, copy=copy)
    assert_view_of(res, p)
    np.testing.assert_array_equal(res, p.numpy(index))


def test_view_keeps_the_array_alive():
    np_a = np.arange(1000, dtype=np.int64)
    p = jix.compact(np_a).plain()
    res = p.numpy(slice(10, 20), copy=False)
    del p
    gc.collect()
    np.testing.assert_array_equal(res, np_a[10:20])


def test_asarray_views_the_source():
    src = np.arange(12, dtype=np.int32).reshape(3, 4)
    a = jix.asarray(src)
    res = a.numpy(copy=False)
    assert_view_of(res, a)
    assert np.shares_memory(res, src)
    # a view of the transposed source keeps its strides
    t = jix.asarray(src.T)
    res = t.numpy(copy=False)
    assert res.strides == src.T.strides
    np.testing.assert_array_equal(res, src.T)


def test_zero_dim():
    p = jix.compact(np.float32(1.5)).plain()
    res = p.numpy(copy=False)
    assert_view_of(res, p)
    assert res.shape == () and res == np.float32(1.5)


def test_sub_array_dtype():
    a = np.zeros((2, 4), np.dtype([("id", "<u4"), ("pos", "<f4", (3,))]))
    a["pos"] = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
    p = jix.dtype_sub_field(jix.compact(a), "pos").plain()
    res = p.numpy(copy=False)
    assert_view_of(res, p)
    assert res.dtype == np.float32
    np.testing.assert_array_equal(res, a["pos"])
    np.testing.assert_array_equal(p.numpy((1, slice(1, 3)), copy=False), a["pos"][1, 1:3])


def test_struct_dtype():
    dt = np.dtype([("x", np.int32), ("y", np.float64)])
    np_a = np.array([(1, 1.5), (2, 2.5), (3, 3.5)], dtype=dt)
    p = jix.compact(np_a).plain()
    res = p.numpy(slice(1, 3), copy=False)
    assert_view_of(res, p)
    assert res.dtype == dt
    np.testing.assert_array_equal(res, np_a[1:3])


def not_viewable():
    np_a = np.arange(12, dtype=np.int32).reshape(3, 4)
    return [
        jix.compact(np_a),
        jix.compact(np_a).plain(mutable=True),
        jix.compact(np_a).plain() + 1,
        jix.compact(np_a).plain().T,
    ]


@pytest.mark.parametrize("i", range(len(not_viewable())))
def test_not_viewable(i):
    a = not_viewable()[i]
    res = a.numpy(copy=None)
    assert_copy(res, a)
    np.testing.assert_array_equal(res, a.numpy())
    with pytest.raises(ValueError, match="copy=False"):
        a.numpy(copy=False)


def test_mutable_view_is_a_copy():
    p = jix.compact(np.zeros(4, dtype=np.int32)).plain(mutable=True)
    res = p.numpy(copy=None)
    p[0] = 7
    assert res[0] == 0


def test_out():
    p = jix.compact(np.arange(4, dtype=np.int32)).plain()
    dst = np.zeros(4, dtype=np.int32)
    assert p.numpy(out=dst, copy=None) is dst
    np.testing.assert_array_equal(dst, [0, 1, 2, 3])
    with pytest.raises(ValueError, match="out"):
        p.numpy(out=dst, copy=False)


@given(data=st.data(), shape=shape_strategy())
@settings(deadline=None)
def test_view_matches_copy(data, shape):
    np_a = np.arange(int(np.prod(shape)), dtype=np.int16).reshape(shape)
    p = jix.compact(np_a).plain()
    index = data.draw(sub_range_strategy(tuple(shape)))
    res = p.numpy(index, copy=False)
    assert_view_of(res, p)
    np.testing.assert_array_equal(res, np_a[index])
