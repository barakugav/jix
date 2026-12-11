# K239 (run 2026-12-11-scan-129-8): jix.repeat scales a fixed block dim by the repeat count and keeps
# it fixed (jix/src/ops/shape_ops/repeat.rs:67-74), so compacting a repeat view of an array with an
# explicit or archive-loaded block shape makes blocks `repeats` times larger than the source's, and
# every one-element read of the result decodes one of them. jix.tile clears the flag instead.
#
# Asserts the correct behavior (block no larger than the source's or tile's), so it FAILS while the
# bug exists. Run with .venv/bin/python.
import io
import math
import time

import numpy as np

import jix


def nbytes(block_shape):
    return math.prod(block_shape) * 4


def one_read_ms(arr):
    t0 = time.perf_counter()
    arr[5, 3]
    return (time.perf_counter() - t0) * 1e3


src = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
failures = []

# 1. explicit block shape
a = jix.compact(src, params={"block_shape": [64, 64]})
for reps in [16, 256]:
    r = jix.repeat(a, reps, dim=0).compact()
    t = jix.tile(a, reps, dim=0).compact()
    assert float(r[5, 3]) == float(src[5 // reps, 3])
    print(
        f"explicit [64, 64], repeat {reps}: block {r.block_shape} ({nbytes(r.block_shape)} B), "
        f"one-element read {one_read_ms(r):.2f} ms; tile: block {t.block_shape} ({nbytes(t.block_shape)} B), "
        f"one-element read {one_read_ms(t):.2f} ms"
    )
    if nbytes(r.block_shape) > max(nbytes(a.block_shape), nbytes(t.block_shape)):
        failures.append(f"explicit repeat {reps}: {r.block_shape} vs source {a.block_shape}, tile {t.block_shape}")

# 2. no block shape set anywhere: written with the default block shape and read back
src2 = np.arange(256 * 64, dtype=np.float32).reshape(256, 64)
m = jix.compact(src2)
buf = io.BytesIO()
jix.write_array(m, buf)
buf.seek(0)
b = jix.read_array(buf)
reps = 64
rm = jix.repeat(m, reps, dim=0).compact()
rb = jix.repeat(b, reps, dim=0).compact()
tb = jix.tile(b, reps, dim=0).compact()
print(
    f"default block {b.block_shape}, repeat {reps}: in-memory {rm.block_shape}, archive-loaded {rb.block_shape} "
    f"({nbytes(rb.block_shape)} B); tile of archive-loaded {tb.block_shape}"
)
if nbytes(rb.block_shape) > max(nbytes(b.block_shape), nbytes(rm.block_shape), nbytes(tb.block_shape)):
    failures.append(f"archive-loaded repeat {reps}: {rb.block_shape} vs in-memory {rm.block_shape}")

assert not failures, "repeat compacts to oversized blocks:\n  " + "\n  ".join(failures)
print("OK")
