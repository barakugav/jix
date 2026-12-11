"""K212: jix.compact keeps the numpy source's default read size (below one block), while
read_array and unpickling floor it at one block.

`Array::compact_with` copies the source's read params before `tune` (jix/src/storage/params.rs:
348-349), so tune's one-block floor (params.rs:492-496) is skipped. jix.compact (jix-py/src/
array.rs:2068) calls compact_with on the numpy-backed Plain, whose read size is
ReadParams::default(). Archive reads and _unpickle_array (which reads an archive) leave read_params
None and get the floor. reduce_array stores read_size only when it differs from
ReadParams::default() (jix-py/src/pickle.rs:29-32), so the round trip changes it.

The checks assert the correct behavior (construction paths and pickle agree), so they FAIL while
the bug exists. Timings are printed as evidence only.
"""

import copy
import io
import pickle
import sys
import time

import numpy as np

import jix

failures = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        failures.append(name)


def reduce_params(arr):
    return arr.__reduce__()[1][2][1]


def roundtrip_archive(arr):
    buf = io.BytesIO()
    jix.write_array(arr, buf)
    buf.seek(0)
    return jix.read_array(buf)


# A: one 32 MiB block. Same compressed array, built four ways.
data = np.random.default_rng(0).standard_normal((2048, 4096)).astype(np.float32)
a = jix.compact(data, params={"block_shape": [2048, 4096]})
b = roundtrip_archive(a)
c = pickle.loads(pickle.dumps(a))
d = copy.copy(a)
times = {}
for name, arr in [("jix.compact", a), ("read_array", b), ("unpickled", c), ("copy.copy", d)]:
    t0 = time.perf_counter()
    r = (arr + 1).numpy()
    times[name] = (time.perf_counter() - t0) * 1e3
    assert np.array_equal(r, data + 1)
    print(f"  {name:12s} (a + 1).numpy() {times[name]:8.1f} ms   reduce params {reduce_params(arr)}")

check(
    "A1 pickle keeps __reduce__ args",
    c.__reduce__()[1] == a.__reduce__()[1],
    f"{reduce_params(a)} -> {reduce_params(c)}",
)
check(
    "A2 jix.compact and read_array agree on read size",
    reduce_params(a) == reduce_params(b),
    f"{reduce_params(a)} vs {reduce_params(b)}",
)
check(
    "A3 copy.copy and pickle agree",
    reduce_params(c) == reduce_params(d),
    f"pickle {reduce_params(c)} vs copy {reduce_params(d)}",
)
check(
    "A4 lazy read of jix.compact result within 3x of read_array",
    times["jix.compact"] < 3 * times["read_array"],
    f"{times['jix.compact']:.0f} ms vs {times['read_array']:.0f} ms",
)

# B: float sum after a pickle round trip (reductions tile by read size, the K150 mechanism).
rng = np.random.default_rng(0)
rng.standard_normal((1024, 1024)), rng.standard_normal((256, 4096))  # the hunter's draw sequence
data2 = (rng.standard_normal((64, 65536)) * 1000).astype(np.float32)
a2 = jix.compact(data2, params={"block_shape": [16, 65536]})  # 4 MiB blocks
c2 = pickle.loads(pickle.dumps(a2))
s_a, s_c = a2.sum().numpy(), c2.sum().numpy()
check(
    "B1 sum unchanged by a pickle round trip", s_a == s_c, f"{s_a!r} vs {s_c!r} (diff {abs(float(s_a) - float(s_c))})"
)

# C: the slowdown grows with the block (each block is decoded about block_bytes / read_size.max times).
print("  growth with block size (jix.compact vs read_array, (a + 1).numpy()):")
for rows in [256, 512, 1024, 2048]:
    x = np.random.default_rng(2).standard_normal((rows, 4096)).astype(np.float32)
    xa = jix.compact(x, params={"block_shape": [rows, 4096]})
    xb = roundtrip_archive(xa)
    ts = []
    for arr in (xa, xb):
        t0 = time.perf_counter()
        (arr + 1).numpy()
        ts.append((time.perf_counter() - t0) * 1e3)
    print(f"    block {rows * 4096 * 4 >> 20:3d} MiB: {ts[0]:8.1f} ms vs {ts[1]:7.1f} ms  ratio {ts[0] / ts[1]:5.1f}x")

print("FAILED:", failures if failures else "none")
sys.exit(1 if failures else 0)
