"""
Tests for shares_storage.
"""

import pickle

import numpy as np
import pytest

import jix

# ---------------------------------------------------------------------------
# shares_storage
# ---------------------------------------------------------------------------


def _views(a):
    """Lazy views that read `a`."""
    b = jix.compact(np.arange(12, dtype=np.float64).reshape(3, 4))
    return [
        a,
        a + 1,
        2.0 - a,
        a + b,
        b * a,
        jix.sqrt(jix.abs(a)),
        a.cast(np.int32),
        a.sum(),
        a.sum(dim=0) + b.max(),
        jix.var(a, dim=1),
        a.T,
        jix.remove_dim(jix.slice(a, (slice(1, 3), slice(2, 3))), 1),
        jix.slice(a, (0, slice(1, 3))),
        a.reshape((4, 3)),
        a.flatten(),
        jix.flip(a, 0),
        jix.roll(a, 1, dim=1),
        jix.tile(a, 2, dim=0),
        jix.broadcast(a, (2, 3, 4)),
        jix.concatenate([b, a]),
        jix.stack([b, b, a]),
        jix.where(b > 3, b, a),
        jix.where(a > 3, b, 0.0),
        jix.isclose(b, a, 1e-5, 1e-8),
    ]


@pytest.mark.parametrize("make", [jix.compact, jix.asarray])
def test_shares_storage_with_views(make):
    a = make(np.arange(12, dtype=np.float64).reshape(3, 4) - 5)
    for v in _views(a):
        assert jix.shares_storage(a, v)
        assert jix.shares_storage(v, a)
        assert jix.shares_storage(v, v)


def test_shares_storage_siblings():
    # Neither reads the other, but both read `a`
    a = jix.compact([[1.0, 2.0], [3.0, 4.0]])
    b = jix.compact([[5.0, 6.0], [7.0, 8.0]])
    assert jix.shares_storage(a + 1, a.T)
    assert jix.shares_storage((a + b).sum(), b - 1)
    assert jix.shares_storage(jix.remove_dim(jix.slice(jix.stack([a, b]), (slice(1, 2),)), 0), (b * 2).sum(dim=0))
    assert not jix.shares_storage(a + 1, b + 1)
    assert not jix.shares_storage(a.T, b.T)


def test_shares_storage_deep_chain():
    a = jix.compact(np.arange(10, dtype=np.int64))
    b = jix.compact(np.arange(10, dtype=np.int64))
    x = a
    for i in range(50):
        x = jix.flip(x + b, 0) if i % 2 else x * 2
    assert jix.shares_storage(x, a)
    assert jix.shares_storage(b, x)
    assert not jix.shares_storage(x, jix.compact(np.arange(10, dtype=np.int64)))


def test_shares_storage_independent_arrays():
    data = np.arange(6, dtype=np.int32)
    a = jix.compact(data)
    assert not jix.shares_storage(a, jix.compact(data))
    # Copies, even of a view
    assert not jix.shares_storage(a, a.compact())
    assert not jix.shares_storage(a, a.plain())
    assert not jix.shares_storage(a, (a + 1).compact())
    assert not jix.shares_storage(a, (a + 1).plain())
    assert not jix.shares_storage(a, pickle.loads(pickle.dumps(a)))


def test_shares_storage_compares_storages_not_memory():
    data = np.arange(6, dtype=np.int32)
    a = jix.asarray(data)
    b = jix.asarray(data)
    assert not jix.shares_storage(a, b)
    assert not jix.shares_storage(a + 1, b + 1)
    # asarray of a jix array returns it as is
    assert jix.shares_storage(a, jix.asarray(a))


def test_shares_storage_scalars():
    s = jix.asarray(2.0)
    a = jix.compact([1.0, 2.0, 3.0])
    assert jix.shares_storage(s, s)
    assert jix.shares_storage(s, a + s)
    assert not jix.shares_storage(s, jix.asarray(2.0))
    assert not jix.shares_storage(a + 2.0, a.compact() + 2.0)


@pytest.mark.parametrize("mmap", [False, True])
def test_shares_storage_read_array(tmp_path, mmap):
    p = tmp_path / "a.jix"
    jix.write_array(jix.compact([1.0, 2.0, 3.0]), p)
    a = jix.read_array(p, mmap=mmap)
    b = jix.read_array(p, mmap=mmap)
    assert jix.shares_storage(a, a * 2)
    assert not jix.shares_storage(a, b)


@pytest.mark.parametrize(
    "other",
    [None, 1, 2.5, [1, 2, 3], np.arange(3), np.float64(1.0), "abc", object()],
)
def test_shares_storage_non_arrays(other):
    a = jix.compact([1, 2, 3])
    assert not jix.shares_storage(a, other)
    assert not jix.shares_storage(other, a)
    assert not jix.shares_storage(other, other)


def test_shares_storage_numpy_arrays():
    # Even NumPy arrays that share memory don't share jix storage
    data = np.arange(6)
    assert not jix.shares_storage(data, data)
    assert not jix.shares_storage(data, data[1:])
    assert not jix.shares_storage(jix.asarray(data), data)
