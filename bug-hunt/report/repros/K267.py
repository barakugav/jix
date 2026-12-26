"""K267: __setitem__ of an inner-shape dtype array refuses a jix Array value of the base dtype,
while the same data as a NumPy array (or a Python scalar) is accepted.

Asserts the CORRECT behavior (jix values follow the same rules as the equal NumPy values), so it
exits 1 while the bug exists.
"""

import sys

import numpy as np

import jix

dt = np.dtype([("a", "<i4", (2,)), ("b", "<i4")])
failures = []


def make(kind):
    x = jix.dtype_sub_field(jix.asarray(np.zeros(3, dt)), "a")  # dtype ('<i4', (2,)), shape (3,)
    return jix.compact(x, mutable=True) if kind == "compact" else x.plain(mutable=True)


def check(kind, label, index, value, expected):
    m = make(kind)
    try:
        m[index] = value
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {kind}: {label}: {type(e).__name__}: {e}")
        failures.append((kind, label))
        return
    got = m.numpy()
    if np.array_equal(got, expected):
        print(f"ok   {kind}: {label}")
    else:
        print(f"FAIL {kind}: {label}: wrong values {got.tolist()}")
        failures.append((kind, label))


for kind in ["compact", "plain"]:
    np_val = np.arange(6, dtype=np.int32).reshape(3, 2)
    expected_full = np_val
    # controls: NumPy values and Python scalars (the K221 fix)
    check(kind, "m[...] = numpy (3,2) i32 [control]", ..., np_val, expected_full)
    check(kind, "m[...] = 5 [control]", ..., 5, np.full((3, 2), 5))
    # the same data as jix Arrays of the base dtype
    check(kind, "m[...] = jix.asarray(numpy (3,2) i32)", ..., jix.asarray(np_val), expected_full)
    check(kind, "m[...] = jix.compact(numpy (3,2) i32)", ..., jix.compact(np_val), expected_full)
    check(kind, "m[...] = lazy jix (a + 0) of (3,2) i32", ..., jix.asarray(np_val) + 0, expected_full)
    check(
        kind,
        "m[1] = jix.compact([7, 8] i32)",
        1,
        jix.compact(np.array([7, 8], np.int32)),
        [[0, 0], [7, 8], [0, 0]],
    )
    check(kind, "m[...] = jix.compact(np.int32(5)) (0-d)", ..., jix.compact(np.int32(5)), np.full((3, 2), 5))
    # a lazily computed value of the array itself, read back through .plain() (still a jix Array)
    m0 = make(kind)
    m0[...] = np_val
    src = jix.compact(m0.numpy()) * 2  # jix result in the base dtype
    check(kind, "m[...] = jix.compact(m.numpy()) * 2", ..., src, np_val * 2)

print(f"{len(failures)} write(s) failed")
sys.exit(1 if failures else 0)
