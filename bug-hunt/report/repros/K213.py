# K213: an array read back from an archive or unpickled targets its stored block's byte size in
# later compactions, so compacting a broadcast of a small one makes one-element (or one-row) blocks;
# the in-memory original and copy.copy use the cache-derived target. Asserts the correct behavior
# (same block shape on every path), so it fails while the bug exists.
import copy
import io
import pickle
import time

import numpy as np

import jix


def read_back(a):
    buf = io.BytesIO()
    jix.write_array(a, buf)
    buf.seek(0)
    return jix.read_array(buf)


def archive_size(a):
    buf = io.BytesIO()
    jix.write_array(a, buf)
    return len(buf.getvalue())


failures = []
cases = [
    ("0-d scalar -> broadcast (1_000_000,)", jix.compact(np.float32(1.5)), lambda b: b.broadcast((1_000_000,))),
    (
        "(1, 8) row -> broadcast (100_000, 8) + 1",
        jix.compact(np.arange(8, dtype=np.float32).reshape(1, 8)),
        lambda b: b.broadcast((100_000, 8)) + 1,
    ),
]
for label, src, view in cases:
    print(label)
    results = {}
    for name, arr in [
        ("original", src),
        ("copy.copy", copy.copy(src)),
        ("pickle", pickle.loads(pickle.dumps(src))),
        ("read_array", read_back(src)),
    ]:
        assert arr.block_shape == src.block_shape
        t0 = time.perf_counter()
        x = jix.compact(view(arr))
        dt = time.perf_counter() - t0
        results[name] = x.block_shape
        print(f"  {name:10s} block {x.block_shape}  archive {archive_size(x):>9} bytes  compact {dt * 1e3:7.1f} ms")
    for name in ("copy.copy", "pickle", "read_array"):
        if results[name] != results["original"]:
            failures.append(f"{label}: {name} block {results[name]} != original {results['original']}")

# Rust compact_ndarray_with path is not reachable here; Python jix.compact with an explicit block
# shape inherits the source's cache-derived target, so its re-compaction matches the default path.
a = jix.compact(np.array([1.5], np.float32), params={"block_shape": [1]})
print("jix.compact(block_shape=[1]) then broadcast+compact:", jix.compact(a.broadcast((1_000_000,))).block_shape)

if failures:
    raise AssertionError("\n".join(failures))
print("OK")
