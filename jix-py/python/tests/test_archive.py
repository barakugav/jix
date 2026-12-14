"""Tests for read_array and write_array with both file paths and file-like objects."""

import io
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import jix

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_array(values, dtype=np.float32):
    return jix.compact(values, dtype=dtype)


# ---------------------------------------------------------------------------
# write_array - file path
# ---------------------------------------------------------------------------


def test_write_array_path_creates_file():
    a = make_array([1.0, 2.0, 3.0, 4.0])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "out.jix"
        jix.write_array(a, p)
        assert p.exists()
        assert p.stat().st_size > 0


def test_write_array_path_string():
    a = make_array([1.0, 2.0, 3.0])
    with tempfile.TemporaryDirectory() as d:
        p = str(Path(d) / "out.jix")
        jix.write_array(a, p)
        assert Path(p).exists()


def test_write_array_path_fails_if_exists():
    a = make_array([1.0, 2.0])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "out.jix"
        jix.write_array(a, p)
        with pytest.raises(Exception):
            jix.write_array(a, p)  # must not exist by default


def test_write_array_path_append():
    a = make_array([1.0, 2.0, 3.0])
    b = make_array([10, 20, 30], dtype=np.int32)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "packed.jix"
        jix.write_array(a, p)
        offset = p.stat().st_size
        jix.write_array(b, p, append=True)

        a2 = jix.read_array(p)
        b2 = jix.read_array(p, offset=offset)
        np.testing.assert_array_equal(a2.numpy(), a.numpy())
        np.testing.assert_array_equal(b2.numpy(), b.numpy())


def test_write_array_path_failure_leaves_no_partial_file(tmp_path):
    a = make_array([1.0, 2.0])
    bad = jix.compact(np.ones(2, dtype=np.int32)) // jix.compact(np.zeros(2, dtype=np.int32))
    p = tmp_path / "out.jix"
    with pytest.raises(ArithmeticError):
        jix.write_array(bad, p)
    assert not p.exists()
    jix.write_array(a, p)
    size = p.stat().st_size
    with pytest.raises(ArithmeticError):
        jix.write_array(bad, p, append=True)
    assert p.stat().st_size == size


# ---------------------------------------------------------------------------
# write_array - file-like object
# ---------------------------------------------------------------------------


def test_write_array_bytesio():
    a = make_array([[1.0, 2.0], [3.0, 4.0]])
    buf = io.BytesIO()
    jix.write_array(a, buf)
    assert buf.tell() > 0


def test_write_array_open_file(tmp_path):
    a = make_array([5, 6, 7, 8], dtype=np.int64)
    p = tmp_path / "out.jix"
    with open(p, "wb") as f:
        jix.write_array(a, f)
    assert p.stat().st_size > 0


def test_write_array_append_mode_file_raises(tmp_path):
    a = make_array([5, 6, 7, 8], dtype=np.int64)
    with open(tmp_path / "out.jix", "ab") as f, pytest.raises(Exception, match="append mode"):
        jix.write_array(a, f)


def test_write_array_bytesio_roundtrip():
    a = make_array([1.0, 2.0, 3.0, 4.0])
    buf = io.BytesIO()
    jix.write_array(a, buf)
    buf.seek(0)
    a2 = jix.read_array(buf)
    np.testing.assert_array_equal(a2.numpy(), a.numpy())


def test_write_array_writer_gets_bytes_it_may_keep():
    class Writer(io.BytesIO):
        def __init__(self):
            super().__init__()
            self.kept = []

        def write(self, b):
            self.kept.append(b)
            return super().write(b)

    a = make_array([1.0, 2.0])
    writer = Writer()
    jix.write_array(a, writer)
    assert writer.kept and all(type(b) is bytes for b in writer.kept)
    writer.seek(0)
    np.testing.assert_array_equal(jix.read_array(writer).numpy(), a.numpy())


def test_write_array_to_a_file_like_does_not_hold_the_gil_while_it_waits_for_the_lock():
    # B streams a mutable array to a file-like whose write() sleeps, C queues a mutation of it, and
    # the main thread waits to read it behind C: it must not hold the GIL B needs to return. A
    # subprocess, so that a deadlock fails on the timeout.
    code = """
import io, threading, time, jix
a = jix.compact(list(range(1000)), mutable=True)
in_write = threading.Event()
class Slow(io.BytesIO):
    def write(self, b):
        if not in_write.is_set():
            in_write.set()
            time.sleep(0.5)
        return super().write(b)
tb = threading.Thread(target=lambda: jix.write_array(a, Slow()))
tb.start()
in_write.wait()
def c():
    a[0] = -1
tc = threading.Thread(target=c)
tc.start()
time.sleep(0.1)
jix.write_array(a, io.BytesIO())
tb.join()
tc.join()
assert a[0] == -1
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_write_array_bad_object():
    a = make_array([1.0])
    with pytest.raises(TypeError):
        jix.write_array(a, 42)


def test_write_array_object_missing_seek():
    class NoSeek:
        def write(self, b):
            return len(b)

        def tell(self):
            return 0

    with pytest.raises(TypeError, match="seek"):
        jix.write_array(make_array([1.0]), NoSeek())


def test_write_array_object_missing_tell():
    class NoTell:
        def write(self, b):
            return len(b)

        def seek(self, offset, whence=0):
            return 0

    with pytest.raises(TypeError, match="tell"):
        jix.write_array(make_array([1.0]), NoTell())


# ---------------------------------------------------------------------------
# read_array - file path
# ---------------------------------------------------------------------------


def test_read_array_path(tmp_path):
    a = make_array([1.0, 2.0, 3.0, 4.0])
    p = tmp_path / "data.jix"
    jix.write_array(a, p)
    a2 = jix.read_array(p)
    np.testing.assert_array_equal(a2.numpy(), a.numpy())


def test_read_array_path_string(tmp_path):
    a = make_array([10, 20, 30], dtype=np.int32)
    p = tmp_path / "data.jix"
    jix.write_array(a, p)
    a2 = jix.read_array(str(p))
    np.testing.assert_array_equal(a2.numpy(), a.numpy())


def test_read_array_path_mmap(tmp_path):
    a = make_array([[1.0, 2.0], [3.0, 4.0]])
    p = tmp_path / "data.jix"
    jix.write_array(a, p)
    a2 = jix.read_array(p, mmap=True)
    np.testing.assert_array_equal(a2.numpy(), a.numpy())


def test_read_array_path_packed(tmp_path):
    a = make_array([1.0, 2.0, 3.0])
    b = make_array([10, 20, 30], dtype=np.int32)
    p = tmp_path / "packed.jix"
    jix.write_array(a, p)
    offset = p.stat().st_size
    jix.write_array(b, p, append=True)
    total = p.stat().st_size

    a2 = jix.read_array(p, offset=0, len=offset)
    b2 = jix.read_array(p, offset=offset, len=total - offset)
    np.testing.assert_array_equal(a2.numpy(), a.numpy())
    np.testing.assert_array_equal(b2.numpy(), b.numpy())


def test_read_array_path_bad_offset(tmp_path):
    a = make_array([1.0])
    p = tmp_path / "data.jix"
    jix.write_array(a, p)
    with pytest.raises(Exception):
        jix.read_array(p, offset=10**9)


# ---------------------------------------------------------------------------
# read_array - file-like object
# ---------------------------------------------------------------------------


def test_read_array_bytesio():
    a = make_array([1.0, 2.0, 3.0, 4.0])
    buf = io.BytesIO()
    jix.write_array(a, buf)
    buf.seek(0)
    a2 = jix.read_array(buf)
    np.testing.assert_array_equal(a2.numpy(), a.numpy())


def test_read_array_open_file(tmp_path):
    a = make_array([5, 6, 7, 8], dtype=np.int64)
    p = tmp_path / "data.jix"
    jix.write_array(a, p)
    with open(p, "rb") as f:
        a2 = jix.read_array(f)
    np.testing.assert_array_equal(a2.numpy(), a.numpy())


def test_read_array_bytesio_2d():
    a = make_array([[1.0, 2.0], [3.0, 4.0]])
    buf = io.BytesIO()
    jix.write_array(a, buf)
    buf.seek(0)
    a2 = jix.read_array(buf)
    assert a2.shape == (2, 2)
    np.testing.assert_array_equal(a2.numpy(), a.numpy())


def test_read_array_reader_at_offset():
    """Reader positioned partway into a packed buffer reads the correct array."""
    a = make_array([1.0, 2.0, 3.0])
    b = make_array([10, 20, 30], dtype=np.int32)
    buf = io.BytesIO()
    jix.write_array(a, buf)
    offset = buf.tell()
    jix.write_array(b, buf)

    buf.seek(offset)
    b2 = jix.read_array(buf)
    np.testing.assert_array_equal(b2.numpy(), b.numpy())


def test_read_array_reader_back_to_back():
    buf = io.BytesIO()
    jix.write_array(make_array([1, 2, 3], dtype=np.int32), buf)
    jix.write_array(make_array([4.0, 5.0]), buf)
    buf.seek(0)
    np.testing.assert_array_equal(jix.read_array(buf).numpy(), [1, 2, 3])
    np.testing.assert_array_equal(jix.read_array(buf).numpy(), [4.0, 5.0])
    assert buf.tell() == len(buf.getvalue())


def test_read_array_reader_mmap_raises():
    buf = io.BytesIO()
    a = make_array([1.0])
    jix.write_array(a, buf)
    buf.seek(0)
    with pytest.raises(ValueError, match="mmap"):
        jix.read_array(buf, mmap=True)


def test_read_array_bad_object():
    with pytest.raises(TypeError):
        jix.read_array(42)


def test_read_array_object_missing_read():
    class NoRead:
        def seek(self, offset, whence=0):
            return 0

        def tell(self):
            return 0

    with pytest.raises(TypeError):
        jix.read_array(NoRead())


def test_read_array_object_missing_seek():
    class NoSeek:
        def read(self, n):
            return b""

        def tell(self):
            return 0

    with pytest.raises(TypeError):
        jix.read_array(NoSeek())


def test_read_array_object_missing_tell():
    class NoTell:
        def read(self, n):
            return b""

        def seek(self, offset, whence=0):
            return 0

    with pytest.raises(TypeError, match="tell"):
        jix.read_array(NoTell())


# ---------------------------------------------------------------------------
# Unusual file-like objects
# ---------------------------------------------------------------------------


class _WriteReturnsNone(io.BytesIO):
    def write(self, b):
        super().write(b)


class _ShortWriter(io.BytesIO):
    """Takes at most 3 bytes per `write()` call."""

    def write(self, b):
        return super().write(bytes(b[:3]))


class _SeekReturnsNone(io.BytesIO):
    """`seek()` returns None instead of the new position, so the caller has to ask `tell()`."""

    def seek(self, offset, whence=0):
        super().seek(offset, whence)


class _NoFlush:
    def __init__(self):
        self._buf = io.BytesIO()

    def write(self, b):
        return self._buf.write(b)

    def seek(self, offset, whence=0):
        return self._buf.seek(offset, whence)

    def tell(self):
        return self._buf.tell()

    def getvalue(self):
        return self._buf.getvalue()


def _incompressible_array():
    # Big enough to take several writes through the buffered writer.
    return make_array(np.random.default_rng(0).random(5000))


@pytest.mark.parametrize("writer_cls", [_WriteReturnsNone, _ShortWriter, _SeekReturnsNone, _NoFlush])
def test_write_array_unusual_writer(writer_cls):
    a = _incompressible_array()
    writer = writer_cls()
    jix.write_array(a, writer)
    a2 = jix.read_array(io.BytesIO(writer.getvalue()))
    np.testing.assert_array_equal(a2.numpy(), a.numpy())


def test_read_array_reader_seek_returns_none():
    a = _incompressible_array()
    buf = io.BytesIO()
    jix.write_array(a, buf)
    reader = _SeekReturnsNone(buf.getvalue())
    np.testing.assert_array_equal(jix.read_array(reader).numpy(), a.numpy())
    assert reader.tell() == len(buf.getvalue())


# ---------------------------------------------------------------------------
# Round-trips across dtypes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float64, np.int32, np.int64, np.uint8],
)
def test_roundtrip_bytesio_dtype(dtype):
    arr = np.arange(12, dtype=dtype).reshape(3, 4)
    a = jix.compact(arr)
    buf = io.BytesIO()
    jix.write_array(a, buf)
    buf.seek(0)
    a2 = jix.read_array(buf)
    np.testing.assert_array_equal(a2.numpy(), arr)


# ---------------------------------------------------------------------------
# write_array + read_array interop: path <-> reader, writer <-> path
# ---------------------------------------------------------------------------


def test_write_path_read_reader(tmp_path):
    a = make_array([1.0, 2.0, 3.0])
    p = tmp_path / "data.jix"
    jix.write_array(a, p)
    with open(p, "rb") as f:
        a2 = jix.read_array(f)
    np.testing.assert_array_equal(a2.numpy(), a.numpy())


def test_write_writer_read_path(tmp_path):
    a = make_array([7, 8, 9], dtype=np.int32)
    p = tmp_path / "data.jix"
    with open(p, "wb") as f:
        jix.write_array(a, f)
    a2 = jix.read_array(p)
    np.testing.assert_array_equal(a2.numpy(), a.numpy())


@pytest.mark.parametrize("kwargs", [{}, {"len": 100}, {"mmap": True}, {"mmap": True, "len": 100}])
def test_read_array_missing_file_raises_file_not_found(tmp_path, kwargs):
    with pytest.raises(FileNotFoundError):
        jix.read_array(tmp_path / "missing.jix", **kwargs)


def test_failed_append_through_dangling_symlink_keeps_the_symlink(tmp_path):
    den = np.ones(100_000, np.int32)
    den[-1] = 0
    failing = jix.asarray(np.ones(100_000, np.int32)) // jix.asarray(den)
    link = tmp_path / "link.jix"
    link.symlink_to(tmp_path / "target.jix")
    with pytest.raises(ArithmeticError):
        jix.write_array(failing, link, append=True)
    assert link.is_symlink()
    assert (tmp_path / "target.jix").stat().st_size == 0


# ---------------------------------------------------------------------------
# pickle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle_roundtrip(protocol):
    data = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    a = jix.compact(data, params={"block_shape": [2, 3, 5], "filters": ["bit-shuffle"]})
    b = pickle.loads(pickle.dumps(a, protocol=protocol))
    np.testing.assert_array_equal(b.numpy(), data)
    assert b.dtype == a.dtype
    assert b.__reduce__()[1] == a.__reduce__()[1]


def test_dim_filters_roundtrip():
    data = np.arange(500, dtype=np.float16).reshape(50, 10) ** 2
    filters = [("delta", {"dim": 0}), ("dim-permute", {"dims": [1, 0]}), ("delta", {"dim": 1}), "byte-shuffle"]
    a = jix.compact(data, params={"block_shape": [16, 4], "filters": filters})
    buf = io.BytesIO()
    jix.write_array(a, buf)
    buf.seek(0)
    np.testing.assert_array_equal(jix.read_array(buf).numpy(), data)


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ("delta:0", ValueError),
        ("delta", TypeError),
        (("delta", {}), TypeError),
        (("delta", {"dim": "x"}), TypeError),
        (("delta", {"dim": 0, "dims": [0]}), TypeError),
        (("byte-shuffle", {"dim": 0}), TypeError),
        ("dim-permute", TypeError),
        (("dim-permute", {"dims": 0}), TypeError),
        # Parse, but do not fit the 2-d block
        (("delta", {"dim": 2}), RuntimeError),
        (("dim-permute", {"dims": [0]}), RuntimeError),
    ],
)
def test_dim_filters_bad_args_raise(bad, error):
    with pytest.raises(error):
        jix.compact(np.zeros((8, 8), np.float32), params={"filters": [bad]})


def test_split_byte_planes():
    # Noisy low bytes and skewed high bytes, which code best with a table per plane
    rng = np.random.default_rng(0x204DDE0B6E4FE574)
    data = (rng.integers(0, 1 << 16, 4096) | rng.integers(0, 4, 4096) << 16).astype(np.uint32)

    def file_bytes(array):
        buf = io.BytesIO()
        jix.write_array(array, buf)
        return buf.getvalue()

    split = file_bytes(jix.compact(data, params={"split_byte_planes": True}))
    assert len(split) < len(file_bytes(jix.compact(data)))

    # The file keeps the setting, so compacting what is read back writes the same file
    back = jix.read_array(io.BytesIO(split))
    np.testing.assert_array_equal(back.numpy(), data)
    assert file_bytes(jix.compact(back)) == split


def test_pickle_struct_dtype():
    dt = np.dtype([("x", np.int16), ("y", np.float64, (2,))])
    data = np.zeros(5, dtype=dt)
    data["x"] = np.arange(5)
    data["y"] = np.arange(10).reshape(5, 2)
    b = pickle.loads(pickle.dumps(jix.compact(data)))
    assert b.dtype == dt
    np.testing.assert_array_equal(b.numpy(), data)


def test_pickle_format():
    a = jix.compact([1, 2, 3], dtype=np.int32)
    func, (version, kind, (archive, params)) = a.__reduce__()
    assert func is jix._unpickle_array
    assert b"jix.jix" not in pickle.dumps(a)
    assert (version, kind) == (1, "Compact")
    params.pop("read_size")
    assert params == {"block_shape_fixed_dims": [False]}
    buf = io.BytesIO()
    jix.write_array(a, buf)
    assert archive == buf.getvalue()


def test_pickle_keeps_params():
    a = jix.compact(np.zeros((8, 8), np.float32), params={"block_shape": [4, 8], "read_size": (64, 128)})
    # Broadcasting unfixes the broadcast dim of the block shape
    row = jix.compact(np.zeros((1, 8), np.float32), params={"block_shape": [1, 8]})
    a2 = jix.compact(row.broadcast((8, 8)), params={"read_size": 32})
    # The read size of a large block array, which a read from the archive would raise to one block
    a3 = jix.compact(np.zeros(1 << 20, np.float32), params={"block_shape": [1 << 19]})
    a3_read_size = a3.__reduce__()[1][2][1]["read_size"]
    for arr, params in [
        (a3, {"block_shape_fixed_dims": [True], "read_size": a3_read_size}),
        (a, {"block_shape_fixed_dims": [True, True], "read_size": (64, 128)}),
        (a2, {"block_shape_fixed_dims": [False, True], "read_size": (32, 32)}),
    ]:
        assert arr.__reduce__()[1][2][1] == params
        assert pickle.loads(pickle.dumps(arr)).__reduce__()[1][2][1] == params


def test_pickle_mmap(tmp_path):
    p = tmp_path / "a.jix"
    jix.write_array(make_array([1.0, 2.0, 3.0]), p)
    b = pickle.loads(pickle.dumps(jix.read_array(p, mmap=True)))
    p.unlink()
    np.testing.assert_array_equal(b.numpy(), [1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    "make",
    [lambda a: a + 1, lambda a: jix.slice(a, (0, slice(1, 2))), lambda a: a.T],
)
def test_pickle_non_compact_raises(make):
    with pytest.raises(TypeError, match=r"calling .compact\(\) or .plain\(\)"):
        pickle.dumps(make(make_array([[1.0, 2.0], [3.0, 4.0]])))


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize(
    "make",
    [
        lambda: np.arange(12, dtype=np.float32).reshape(3, 4),
        lambda: np.asfortranarray(np.arange(12, dtype=np.int64).reshape(3, 4)),
        lambda: np.arange(24, dtype=np.uint8).reshape(4, 6)[::2, 1::2],
        lambda: np.zeros((0, 3), dtype=np.float64),
    ],
)
def test_pickle_plain_roundtrip(protocol, make):
    data = make()
    a = jix.asarray(data)
    b = pickle.loads(pickle.dumps(a, protocol=protocol))
    assert b.dtype == a.dtype
    np.testing.assert_array_equal(b.numpy(), data)
    assert b.__reduce__()[1][:2] == (1, "Plain")
    # The memory order survives, so the unpickled array reads in the same order
    assert b.numpy().flags.f_contiguous == a.numpy().flags.f_contiguous


def test_pickle_plain_format():
    data = np.array([1, 2, 3], dtype=np.int32)
    func, (version, kind, (np_arr, params)) = jix.asarray(data).__reduce__()
    assert func is jix._unpickle_array
    assert (version, kind) == (1, "Plain")
    params.pop("read_size")
    assert params == {}
    assert type(np_arr) is np.ndarray
    np.testing.assert_array_equal(np_arr, data)


def test_pickle_plain_of_a_lazy_view():
    a = jix.compact(np.arange(6, dtype=np.float32).reshape(2, 3))
    b = pickle.loads(pickle.dumps((a * 2).plain()))
    np.testing.assert_array_equal(b.numpy(), np.arange(6, dtype=np.float32).reshape(2, 3) * 2)


def test_pickle_plain_struct_and_inner_shape_dtypes():
    dt = np.dtype([("x", np.int16), ("y", np.float64, (2,))])
    data = np.zeros(5, dtype=dt)
    data["x"] = np.arange(5)
    data["y"] = np.arange(10).reshape(5, 2)

    b = pickle.loads(pickle.dumps(jix.asarray(data)))
    assert b.dtype == dt
    np.testing.assert_array_equal(b.numpy(), data)

    # `numpy()` expands an inner shape into trailing dims, so the pickle keeps the dtype
    y = jix.dtype_sub_field(jix.asarray(data), "y").plain()
    assert y.__reduce__()[1][2][1]["dtype"] == np.dtype((np.float64, (2,)))
    b = pickle.loads(pickle.dumps(y))
    assert (b.dtype, b.shape) == (y.dtype, y.shape)
    np.testing.assert_array_equal(b.numpy(), data["y"])


@pytest.mark.parametrize("value", [2.5, 7, True, np.float32(1.5), np.array(3, dtype=np.uint16)])
def test_pickle_scalar(value):
    a = jix.asarray(value)
    assert a.__reduce__()[1][:2] == (1, "Plain")
    b = pickle.loads(pickle.dumps(a))
    assert (b.dtype, b.shape) == (a.dtype, ())
    np.testing.assert_array_equal(b.numpy(), a.numpy())


@pytest.mark.parametrize(
    ("np_arr", "dtype", "error", "match"),
    [
        # A different base dtype would read the wrong number of bytes per element
        (np.zeros((2, 2), np.int8), np.dtype((np.float64, (2,))), ValueError, "does not match"),
        (np.zeros(4, np.int32), np.dtype(np.int64), ValueError, "does not match"),
        # The trailing dims don't match the inner shape
        (np.zeros((2, 3)), np.dtype((np.float64, (2,))), ValueError, "not compatible"),
        ("not an array", np.dtype(np.float64), TypeError, None),
        (np.zeros(2), "float64", TypeError, None),
    ],
)
def test_unpickle_plain_bad_input_raises(np_arr, dtype, error, match):
    with pytest.raises(error, match=match):
        jix._unpickle_array(1, "Plain", (np_arr, {"dtype": dtype}))


def test_pickle_plain_keeps_read_size():
    a = jix.asarray(np.zeros((8, 8), np.float32), params={"read_size": 32})
    assert a.__reduce__()[1][2][1] == {"read_size": (32, 32)}
    assert pickle.loads(pickle.dumps(a)).__reduce__()[1][2][1] == {"read_size": (32, 32)}


@pytest.mark.parametrize(
    ("version", "kind", "args", "match"),
    [
        (2, "Compact", (b"", {}), "version 2"),
        (1, "Scalar", (b"", {}), 'kind "Scalar"'),
    ],
)
def test_unpickle_bad_input_raises(version, kind, args, match):
    with pytest.raises(ValueError, match=match):
        jix._unpickle_array(version, kind, args)


def test_unpickle_bad_archive_raises():
    with pytest.raises(RuntimeError, match="invalid header magic"):
        jix._unpickle_array(1, "Compact", (b"not a jix archive", {}))


def test_unpickle_ignores_unknown_params():
    a = jix.compact([1.0, 2.0, 3.0])
    func, (version, kind, (archive, params)) = a.__reduce__()
    b = func(version, kind, (archive, {**params, "from_a_newer_jix": 1}))
    np.testing.assert_array_equal(b.numpy(), [1.0, 2.0, 3.0])
