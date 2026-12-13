import copy
import io
import pickle

import numpy as np
import pytest

import jix


def kind(a):
    return a.__reduce__()[1][1]


@pytest.mark.parametrize("copy_fn", [copy.copy, copy.deepcopy])
def test_copy_compact(copy_fn):
    data = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    a = jix.compact(data, params={"block_shape": [2, 3, 5], "read_size": (64, 128)})
    b = copy_fn(a)
    assert b is not a
    assert b.dtype == a.dtype
    np.testing.assert_array_equal(b.numpy(), data)
    assert kind(b) == "Compact"
    # Same blocks and params
    assert b.__reduce__()[1] == a.__reduce__()[1]


@pytest.mark.parametrize("copy_fn", [copy.copy, copy.deepcopy])
def test_copy_compact_mmap_outlives_the_file(copy_fn, tmp_path):
    p = tmp_path / "a.jix"
    jix.write_array(jix.compact([1.0, 2.0, 3.0]), p)
    b = copy_fn(jix.read_array(p, mmap=True))
    p.unlink()
    np.testing.assert_array_equal(b.numpy(), [1.0, 2.0, 3.0])


@pytest.mark.parametrize("copy_fn", [copy.copy, copy.deepcopy])
def test_copy_plain_does_not_share_the_numpy_buffer(copy_fn):
    data = np.asfortranarray(np.arange(12, dtype=np.int64).reshape(3, 4))
    a = jix.asarray(data, params={"read_size": 32})
    b = copy_fn(a)
    expected = data.copy()
    data[0, 0] = 100
    assert a.numpy()[0, 0] == 100
    np.testing.assert_array_equal(b.numpy(), expected)
    assert kind(b) == "Plain"
    assert b.__reduce__()[1][2][1] == {"read_size": (32, 32)}
    # The memory order survives
    assert b.numpy().flags.f_contiguous


@pytest.mark.parametrize("copy_fn", [copy.copy, copy.deepcopy])
def test_copy_plain_struct_and_inner_shape_dtypes(copy_fn):
    dt = np.dtype([("x", np.int16), ("y", np.float64, (2,))])
    data = np.zeros(5, dtype=dt)
    data["x"] = np.arange(5)
    data["y"] = np.arange(10).reshape(5, 2)

    b = copy_fn(jix.asarray(data))
    assert b.dtype == dt
    np.testing.assert_array_equal(b.numpy(), data)

    y = jix.dtype_sub_field(jix.asarray(data), "y").plain()
    b = copy_fn(y)
    assert (b.dtype, b.shape) == (y.dtype, y.shape)
    np.testing.assert_array_equal(b.numpy(), data["y"])


@pytest.mark.parametrize("copy_fn", [copy.copy, copy.deepcopy])
@pytest.mark.parametrize("value", [2.5, 7, True, np.array(3, dtype=np.uint16)])
def test_copy_scalar(copy_fn, value):
    a = jix.asarray(value)
    b = copy_fn(a)
    assert (b.dtype, b.shape) == (a.dtype, ())
    np.testing.assert_array_equal(b.numpy(), a.numpy())


@pytest.mark.parametrize("copy_fn", [copy.copy, copy.deepcopy])
@pytest.mark.parametrize(
    "make",
    [lambda a: a + 1, lambda a: jix.slice(a, (0, slice(1, 2))), lambda a: a.T],
)
def test_copy_view_raises(copy_fn, make):
    v = make(jix.compact([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(TypeError, match=r"Can't copy .* consider calling .compact\(\) or .plain\(\)"):
        copy_fn(v)


def test_deepcopy_keeps_shared_references_shared():
    a = jix.compact([1, 2, 3])
    b, c = copy.deepcopy([a, a])
    assert b is c
    assert b is not a


def test_compaction_of_a_view_of_a_read_back_array_makes_the_original_blocks():
    a = jix.compact(np.float32(1.5))
    buf = io.BytesIO()
    jix.write_array(a, buf)
    buf.seek(0)
    read_back = [pickle.loads(pickle.dumps(a)), jix.read_array(buf)]
    block_shape = jix.compact(a.broadcast((1_000_000,))).block_shape
    assert block_shape[0] > 1
    for b in read_back:
        assert jix.compact(b.broadcast((1_000_000,))).block_shape == block_shape
