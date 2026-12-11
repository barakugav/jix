"""K223: Array.__setitem__ of an untyped Python int beyond the f16 finite range (+-65504).

The __setitem__ docstring (jix-py/src/array.rs:942) promises
"OverflowError: If `value` is a Python `int` out of the range of the dtype", and the same value
spelled as a Python float (70000.0) does raise OverflowError on the same path. The Python int is
instead rounded to +-inf and written without any error.

This repro asserts the documented (correct) behavior, so it FAILS while the bug exists.
Run: .venv/bin/python bug-hunt/report/repros/K223.py
"""

import numpy as np

import jix


def new_mutable(kind, data):
    if kind == "compact":
        return jix.compact(data, mutable=True)
    return jix.asarray(data).plain(mutable=True)


failures = []
for kind in ["compact", "plain"]:
    # Control: the Python float of the same value raises, array unchanged.
    a = new_mutable(kind, np.zeros(2, dtype=np.float16))
    try:
        a[0] = 70000.0
        print(f"{kind}: a[0] = 70000.0 -> stored {a.numpy()}")
    except OverflowError as e:
        print(f"{kind}: a[0] = 70000.0 -> OverflowError: {e}")

    # Control: the largest Python int that still rounds to a finite f16 value is accepted.
    a[0] = 65519
    print(f"{kind}: a[0] = 65519 -> stored {a.numpy()}")
    a[0] = 0

    for value in [70000, 65520, -70000, 2**40]:
        a = new_mutable(kind, np.zeros(2, dtype=np.float16))
        try:
            a[0] = value
        except OverflowError as e:
            print(f"{kind}: a[0] = {value} -> OverflowError: {e}")
            if not np.array_equal(a.numpy(), np.zeros(2, dtype=np.float16)):
                failures.append(f"{kind} {value}: array changed after the error: {a.numpy()}")
            continue
        got = a.numpy()
        print(f"{kind}: a[0] = {value} -> no error, stored {got}")
        failures.append(f"{kind} {value}: expected OverflowError, got stored {got}")

    # Contrast: a list of ints becomes a typed i64 numpy array, which the safe-cast rule refuses.
    a = new_mutable(kind, np.zeros(2, dtype=np.float16))
    try:
        a[...] = [70000, 1]
        print(f"{kind}: a[...] = [70000, 1] -> no error, stored {a.numpy()}")
    except (OverflowError, TypeError) as e:
        print(f"{kind}: a[...] = [70000, 1] -> {type(e).__name__}: {e}")

print()
if failures:
    print("FAIL:")
    for f in failures:
        print("  " + f)
    raise SystemExit(1)
print("PASS")
