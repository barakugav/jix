import copy
import operator
import pickle
import re
import threading

import numpy as np
import pytest

import jix

KINDS = ["compact", "plain"]


def new_mutable(kind, data, **params):
    if kind == "compact":
        return jix.compact(data, params=params or None, mutable=True)
    return jix.asarray(data).plain(mutable=True)


def mutable_arrays(data):
    yield jix.compact(data, mutable=True)
    yield jix.compact(data, params={"block_shape": [1, 2]}, mutable=True)
    yield jix.compact(data).compact(mutable=True)
    yield jix.compact(data).plain(mutable=True)


def test_immutable_by_default(tmp_path):
    p = tmp_path / "a.jix"
    jix.write_array(jix.compact([1, 2, 3]), p)
    a = jix.compact([1, 2, 3])
    for arr in [a, a.plain(), jix.asarray(np.arange(3)), jix.read_array(p), a + 1]:
        assert not arr.mutable
        with pytest.raises(ValueError, match="not mutable"):
            arr[0] = 5
    np.testing.assert_array_equal(a.numpy(), [1, 2, 3])


def test_constructors(tmp_path):
    data = np.arange(12, dtype=np.int32).reshape(3, 4)
    p = tmp_path / "a.jix"
    jix.write_array(jix.compact(data), p)
    for a in [*mutable_arrays(data), jix.read_array(p, mutable=True)]:
        assert a.mutable
        assert a.dtype == data.dtype
        np.testing.assert_array_equal(a.numpy(), data)
        a[0, 0] = -1
        assert a.numpy()[0, 0] == -1
    with pytest.raises(ValueError, match="mmap"):
        jix.read_array(p, mmap=True, mutable=True)


def test_compact_keeps_block_shape():
    a = jix.compact(np.zeros((4, 6)), params={"block_shape": [2, 3]}, mutable=True)
    assert a.block_shape == (2, 3)
    assert a.plain(mutable=True).block_shape is None
    assert "Compact" in str(a)


@pytest.mark.parametrize(
    "index, value",
    [
        ((1, 2), 7),
        (1, 5),
        ((slice(None), slice(1, 3)), np.ones((3, 2), dtype=np.int64)),
        ((slice(None), 1), [7, 8, 9]),
        ((slice(None), slice(2, 4)), [7, 8]),
        ((Ellipsis, 0), np.int32(-3)),
        ((slice(1, 1),), 3),
        (Ellipsis, np.arange(12).reshape(3, 4) * 10),
    ],
)
def test_setitem(index, value):
    data = np.arange(12, dtype=np.int64).reshape(3, 4)
    for a in mutable_arrays(data):
        expected = data.copy()
        expected[index] = value
        a[index] = value
        np.testing.assert_array_equal(a.numpy(), expected)


def test_setitem_jix_values():
    data = np.arange(12, dtype=np.float64).reshape(3, 4)
    b = jix.compact(np.full((3, 4), 2.0))
    for a in mutable_arrays(data):
        a[...] = b * 3
        a[0] = jix.compact([1, 2, 3, 4])
        a[1:, 3] = b.plain()[1:, 0]
        expected = np.full((3, 4), 6.0)
        expected[0] = [1, 2, 3, 4]
        expected[1:, 3] = 2.0
        np.testing.assert_array_equal(a.numpy(), expected)


@pytest.mark.parametrize("kind", KINDS)
def test_setitem_strided_values(kind):
    # Plain values are written straight from their memory, at their own strides
    src = np.arange(24, dtype=np.int64).reshape(4, 3, 2)
    a = new_mutable(kind, np.zeros((2, 3, 4), dtype=np.int64))
    expected = np.zeros((2, 3, 4), dtype=np.int64)
    for index, value in [
        (Ellipsis, src.T),
        ((slice(None), 1), src.T[:, 0] + 100),
        ((0, slice(None), slice(1, 3)), src[1:3, :, 0].T + 200),
        ((slice(None), slice(None), 2), np.arange(3) + 300),
        ((1, 2), (np.arange(24) + 400)[::6]),
        (Ellipsis, jix.asarray(src.T + 500)),
        ((slice(None), 0, 0), jix.asarray(np.int64(600))),
        (1, jix.asarray(src + 700).T.slice(1)),
        # lazy values, broadcast with leading and dropped dims inserted
        ((slice(None), 1), jix.asarray(np.arange(4)) + 800),
        ((slice(None), slice(None), 3), jix.asarray(np.arange(3).reshape(1, 3)) + 900),
        ((0, slice(1, 3)), jix.asarray(np.arange(4).reshape(1, 4)) + 1000),
    ]:
        a[index] = value
        expected[index] = value.numpy() if isinstance(value, jix.Array) else value
        np.testing.assert_array_equal(a.numpy(), expected)
    np.testing.assert_array_equal(src, np.arange(24).reshape(4, 3, 2))


@pytest.mark.parametrize("kind", KINDS)
def test_setitem_errors(kind):
    a = new_mutable(kind, np.zeros((3, 4), dtype=np.int32))
    with pytest.raises(IndexError):
        a[3] = 1
    # as the other ops, jix raises RuntimeError on a broadcast error
    with pytest.raises(RuntimeError, match="broadcast"):
        a[0] = np.array([1, 2, 3], dtype=np.int32)
    with pytest.raises(TypeError):
        a[0] = "abc"
    np.testing.assert_array_equal(a.numpy(), np.zeros((3, 4)))


@pytest.mark.parametrize(
    "dtype, value",
    [
        (np.int32, 7),
        (np.int32, True),
        (np.int32, np.int16(7)),
        (np.int32, np.array([7, 7], dtype=np.uint16)),
        (np.int64, [7, 7]),
        (np.uint8, 7),
        (np.float32, 7),
        (np.float32, 7.5),
        (np.float32, np.float16(7.5)),
        (np.float64, [7, 7]),
        (np.float64, jix.compact([7, 7], dtype=np.int64)),
        (np.complex64, 7.5),
        (np.complex128, np.float64(7.5)),
        (np.bool_, np.array([True, True])),
    ],
)
def test_setitem_safe_cast(dtype, value):
    for a in mutable_arrays(np.zeros((2, 2), dtype=dtype)):
        a[...] = value
        assert a.dtype == dtype
        np.testing.assert_array_equal(a.numpy(), np.full((2, 2), value if np.ndim(value) == 0 else value[0]))


@pytest.mark.parametrize(
    "dtype, value",
    [
        (np.int32, 7.0),
        (np.int32, [7, 7]),
        (np.int32, np.int64(7)),
        (np.int32, np.array([7, 7], dtype=np.uint32)),
        (np.int32, jix.compact([7, 7], dtype=np.int64)),
        (np.uint8, -7 + 0j),
        (np.uint8, np.int8(7)),
        (np.float32, np.float64(7.5)),
        (np.float32, [7.5, 7.5]),
        (np.float32, np.array([7, 7], dtype=np.int32)),
        (np.float64, 7j),
        (np.bool_, 1),
    ],
)
@pytest.mark.parametrize("kind", KINDS)
def test_setitem_unsafe_cast_raises(kind, dtype, value):
    a = new_mutable(kind, np.zeros(2, dtype=dtype))
    with pytest.raises(TypeError, match="Cannot safely cast"):
        a[...] = value
    np.testing.assert_array_equal(a.numpy(), np.zeros(2, dtype=dtype))


@pytest.mark.parametrize("kind", KINDS)
def test_setitem_python_int_out_of_range_raises(kind):
    a = new_mutable(kind, np.zeros(2, dtype=np.uint8))
    for value in [256, -1]:
        with pytest.raises(OverflowError):
            a[0] = value
    a[0] = 255
    np.testing.assert_array_equal(a.numpy(), [255, 0])

    a = new_mutable(kind, np.zeros(2, dtype=np.float16))
    for value in [70000, -70000, 2**64 - 1]:
        with pytest.raises(OverflowError):
            a[0] = value
    a[0] = 65504
    np.testing.assert_array_equal(a.numpy(), [65504, 0])


@pytest.mark.parametrize("kind", KINDS)
def test_setitem_inner_shape_dtype(kind):
    dt = np.dtype([("a", "<i4", (2,)), ("b", "<i4")])
    x = jix.dtype_sub_field(jix.asarray(np.zeros(3, dt)), "a")
    m = jix.compact(x, mutable=True) if kind == "compact" else x.plain(mutable=True)
    m[1] = np.array([7, 8], np.int32)
    m[2] = np.array([9, 10], np.uint16)
    np.testing.assert_array_equal(m.numpy(), [[0, 0], [7, 8], [9, 10]])
    m[0] = m[1]  # indexing reads a NumPy array
    m[...] = m.numpy() * 2
    np.testing.assert_array_equal(m.numpy(), [[14, 16], [14, 16], [18, 20]])
    m[...] = np.array([1, 2], np.int16)  # broadcast, safe cast
    np.testing.assert_array_equal(m.numpy(), [[1, 2]] * 3)
    m[1:] = 5
    np.testing.assert_array_equal(m.numpy(), [[1, 2], [5, 5], [5, 5]])
    with pytest.raises(TypeError):
        m[0] = 1.5
    with pytest.raises(ValueError):
        m[0] = np.array([1, 2, 3], np.int32)


def test_shares_storage_visits_a_shared_sub_expression_once():
    a = jix.compact(np.full(4, 2.0), mutable=True)
    x = a + 0
    for _ in range(60):
        x = 0.5 * (x + a / x)  # reads the previous x twice, 2^60 paths
    t = jix.compact(np.zeros(4), mutable=True)
    assert not jix.shares_storage(x, t)
    assert jix.shares_storage(x, a)
    t[...] = x
    np.testing.assert_allclose(t.numpy(), np.sqrt(2.0))


@pytest.mark.parametrize("kind", KINDS)
def test_shares_storage(kind):
    a = new_mutable(kind, np.zeros((3, 4)))
    b = jix.compact(np.ones((3, 4)))
    np_arr = np.ones(4)
    for x, y in [(a, a), (a, a + 1), (a + 1, a.T.sum(dim=0)), (b + a, a), (jix.asarray(a), a), (b * 2, a + b)]:
        assert jix.shares_storage(x, y)
        assert jix.shares_storage(y, x)
    for x, y in [(a, b), (a, a.plain()), (a, a.compact()), (jix.asarray(np_arr), jix.asarray(np_arr)), (a + 1, b + 1)]:
        assert not jix.shares_storage(x, y)
        assert not jix.shares_storage(y, x)


@pytest.mark.parametrize("kind", KINDS)
def test_setitem_from_self_raises(kind):
    a = new_mutable(kind, np.zeros((3, 4)))
    b = new_mutable(kind, np.ones((3, 4)))
    for value in [a, a + 1, jix.compact(np.ones(4)) + a, b + a, a.T.T, a.sum(dim=0)]:
        with pytest.raises(ValueError, match="depends on this array"):
            a[...] = value
    np.testing.assert_array_equal(a.numpy(), np.zeros((3, 4)))
    a[...] = a.plain() + 1
    np.testing.assert_array_equal(a.numpy(), np.ones((3, 4)))


@pytest.mark.parametrize("kind", KINDS)
def test_setitem_from_other_mutable(kind):
    a = new_mutable(kind, np.zeros((3, 4)))
    b = new_mutable(kind, np.ones((3, 4)))
    a[...] = b
    a[0] = b.sum(dim=0) + b.T.T.sum(dim=0) + jix.compact(np.ones(4))
    np.testing.assert_array_equal(a.numpy(), [[7] * 4, [1] * 4, [1] * 4])


@pytest.mark.parametrize("kind", KINDS)
def test_same_storage_is_mutable(kind):
    a = new_mutable(kind, np.zeros(3, dtype=np.int32))
    b = jix.asarray(a, dtype=np.int32)
    assert b is not a and b.mutable
    b[0] = 5
    np.testing.assert_array_equal(a.numpy(), [5, 0, 0])


@pytest.mark.parametrize("kind", KINDS)
def test_views_see_writes(kind):
    a = new_mutable(kind, np.zeros((3, 4), dtype=np.int64))
    view = (a + 1).sum(dim=1)
    t = a.T
    assert not view.mutable and not t.mutable
    a[1] = 10
    np.testing.assert_array_equal(view.numpy(), [4, 44, 4])
    assert t[2, 1] == 10
    a[...] = 0
    np.testing.assert_array_equal(view.numpy(), [4, 4, 4])


NO_OP_OPS = {
    "floor": jix.floor,
    "ceil": jix.ceil,
    "round": jix.round,
    "clamp": lambda a: a.clamp(),
    "pos": lambda a: +a,
    "abs": abs,
    "real": lambda a: a.real,
    "byteswap": jix.byteswap,
    "where_scalar": lambda a: jix.where(True, a, 0),
    "where_same": lambda a: jix.where(np.array(True), a, a),
    "broadcast": lambda a: a.broadcast(a.shape),
    "insert_dim": lambda a: a.insert_dim(()),
    "squeeze": lambda a: a.squeeze(),
    "permute_dims": lambda a: a.permute_dims([0, 1]),
    "reshape": lambda a: a.reshape(a.shape),
    "concat": lambda a: jix.concat([a]),
    "repeat": lambda a: a.repeat(1, 0),
    "flip": lambda a: a.flip(()),
    "roll": lambda a: a.roll(0, 0),
    "tile": lambda a: a.tile(1, 0),
}


@pytest.mark.parametrize("op", NO_OP_OPS.values(), ids=NO_OP_OPS.keys())
def test_no_op_result_of_a_mutable_array_is_read_only(op):
    # uint8: rounding, abs, real and byteswap are no-ops for it
    a = jix.compact(np.arange(6, dtype=np.uint8).reshape(2, 3), mutable=True)
    r = op(a)
    assert not r.mutable
    a[0, 0] = 99
    assert r.numpy().flat[0] == 99


IN_PLACE_OPS = {
    "+": operator.iadd,
    "-": operator.isub,
    "*": operator.imul,
    "/": operator.itruediv,
    "//": operator.ifloordiv,
    "%": operator.imod,
    "**": operator.ipow,
    "&": operator.iand,
    "|": operator.ior,
    "^": operator.ixor,
    "<<": operator.ilshift,
    ">>": operator.irshift,
}


@pytest.mark.parametrize("op", IN_PLACE_OPS)
@pytest.mark.parametrize("mutable", [False, True])
def test_in_place_op_raises(op, mutable):
    a = jix.compact(np.arange(4, dtype=np.int64), mutable=mutable)
    with pytest.raises(TypeError, match=f"use `a = a {re.escape(op)} b`"):
        IN_PLACE_OPS[op](a, 1)


def test_readonly():
    a = jix.compact(np.arange(4, dtype=np.int32), mutable=True)
    r = a.readonly()
    assert not r.mutable and r.dtype == a.dtype
    a[0] = 7
    assert r[0] == 7
    assert r.readonly() is r


@pytest.mark.parametrize("copy_fn", [copy.copy, copy.deepcopy, lambda a: pickle.loads(pickle.dumps(a))])
def test_copy_and_pickle_keep_mutability(copy_fn):
    data = np.arange(12, dtype=np.int32).reshape(3, 4)
    for a in [*mutable_arrays(data), jix.compact(data), jix.compact(data).plain()]:
        b = copy_fn(a)
        assert b.mutable == a.mutable
        np.testing.assert_array_equal(b.numpy(), data)
        if b.mutable:
            b[0] = -1
            # independent of the original
            np.testing.assert_array_equal(a.numpy(), data)
            assert (b.numpy()[0] == -1).all()


def test_unpickled_plain_does_not_write_the_pickled_numpy_array():
    a = jix.compact(np.arange(4)).plain(mutable=True)
    np_arr = a.numpy()
    _, args = a.__reduce__()
    b = jix._unpickle_array(*args[:2], (np_arr, args[2][1]))
    b[0] = 100
    np.testing.assert_array_equal(np_arr, np.arange(4))


@pytest.mark.parametrize("kind", KINDS)
def test_threads(kind):
    n = 64
    a = new_mutable(kind, np.zeros((8, n), dtype=np.int64), block_shape=[1, 16])
    view = a.sum(dim=1)

    errors = []

    def worker(row):
        try:
            for i in range(n):
                a[row, i] = i
                # every element is either still zero or its own index
                r = a.numpy(row)
                assert ((r == 0) | (r == np.arange(n))).all()
                str(a)
                view.numpy()
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(row,)) for row in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    np.testing.assert_array_equal(a.numpy(), np.tile(np.arange(n), (8, 1)))
