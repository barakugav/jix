"""K221: a mutable array whose dtype has an inner shape (e.g. ('<i4', (2,))) rejects every NumPy
value and every Python scalar in __setitem__, even the array's own `.numpy()` data.

NumPy always expands a sub-array dtype into trailing dims, so `Operand::from_any` of any NumPy
value yields the BASE dtype with extra dims, and `cast_safe` (jix-py/src/ops/elementwise/casting.rs)
requires exact dtype equality for a non-scalar target dtype.

Asserts the CORRECT behavior: each write below succeeds and stores the expected values.
Run: .venv/bin/python bug-hunt/report/repros/K221.py
"""

import numpy as np

import jix

dt = np.dtype([("a", "<i4", (2,)), ("b", "<i4")])
src = np.zeros(3, dt)
src["a"] = np.arange(6, dtype=np.int32).reshape(3, 2)
x = jix.dtype_sub_field(jix.asarray(src), "a")  # dtype ('<i4', (2,)), shape (3,)

failures = []


def check(name, make_target, index, value, expected):
    m = make_target()
    assert m.mutable and m.dtype == np.dtype(("<i4", (2,))) and m.shape == (3,), (m.dtype, m.shape)
    try:
        m[index] = value(m) if callable(value) else value
    except Exception as e:  # noqa: BLE001
        failures.append(name)
        print(f"FAIL {name}: {type(e).__name__}: {e}")
        return
    got = m.numpy()
    if not np.array_equal(got, expected):
        failures.append(name)
        print(f"FAIL {name}: wrong values {got.tolist()} != {expected.tolist()}")
    else:
        print(f"ok   {name}")


base = src["a"].copy()  # (3, 2) int32


def compact_m():
    return jix.compact(x, mutable=True)


def plain_m():
    return x.plain(mutable=True)


for kind, make in [("compact", compact_m), ("plain", plain_m)]:
    # The array's own data, written back unchanged (an identity write).
    check(f"{kind}: m[...] = m.numpy()", make, ..., lambda m: m.numpy(), base)
    check(f"{kind}: m[0] = m[0]", make, 0, lambda m: m[0], base)
    e = base.copy()
    e[1] = [7, 8]
    check(f"{kind}: m[1] = np.array([7, 8], int32)", make, 1, np.array([7, 8], np.int32), e)
    e = base.copy()
    e[:] = [9, 10]
    v = np.array([9, 10], np.int32)
    check(f"{kind}: m[...] = np.array([9, 10], int32) (broadcast)", make, ..., v, e)
    check(f"{kind}: m[...] = 0", make, ..., 0, np.zeros((3, 2), np.int32))
    # Control: a jix array of the identical inner-shape dtype is accepted today.
    check(f"{kind}: m[...] = x (jix array, same dtype) [control]", make, ..., x, base)

# Related: asarray / cast to an inner-shape dtype from data whose trailing dims match.
try:
    r = jix.asarray(np.zeros((3, 2), np.int32), dtype=np.dtype(("<i4", (2,))))
    print("ok   asarray(np (3,2) i4, dtype=('<i4',(2,))) ->", r.dtype, r.shape)
except Exception as e:  # noqa: BLE001
    print(f"note asarray(np (3,2) i4, dtype=('<i4',(2,))): {type(e).__name__}: {e}")

# Contrast: a struct dtype (which NumPy keeps intact) IS writable from NumPy values.
ms = jix.compact(np.zeros(3, dt), mutable=True)
v = np.zeros((), dt)
v["a"] = [5, 6]
v["b"] = 1
ms[0] = v
print("ok   struct dtype: ms[0] = np 0-d struct value ->", ms.numpy()[0].tolist())

if failures:
    raise SystemExit(f"{len(failures)} write(s) failed: {failures}")
print("all writes ok")
