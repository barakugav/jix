"""K225: __setitem__ does not strip leading length-1 dims of the value, as NumPy assignment does.

Asserts the NumPy behavior, so it fails while the bug exists. Prints each case first.
"""

import numpy as np

import jix

print("numpy", np.__version__)

CASES = [
    # (array shape, index, value) - every case is accepted by NumPy assignment
    ((2, 3), 1, np.ones((1, 3))),  # row from y[i:i+1] or a keepdims reduction
    ((2, 3), Ellipsis, np.ones((1, 2, 3))),  # no dropped dim, extra leading unit dim
    ((2, 3), (slice(None), 1), np.ones((1, 2))),  # value has more dims than the region
    ((2, 3), 1, "lazy"),  # a lazy jix value of shape (1, 3) takes the slow path too
]

failures = []
for shape, index, value in CASES:
    x = np.zeros(shape)
    if isinstance(value, str):
        jvalue = jix.asarray(np.ones((1, 3))) + 0.0
        nvalue = jvalue.numpy()
    else:
        jvalue = nvalue = value
    x[index] = nvalue
    a = jix.compact(np.zeros(shape), mutable=True)
    vshape = getattr(nvalue, "shape", None)
    try:
        a[index] = jvalue
        got = a.numpy()
        ok = np.array_equal(got, x)
        print(f"shape={shape} index={index!r} value={vshape}: jix ok, equal to numpy: {ok}")
        if not ok:
            failures.append((shape, index, vshape, "wrong values"))
    except Exception as e:  # noqa: BLE001
        print(f"shape={shape} index={index!r} value={vshape}: jix raises {type(e).__name__}: {e}")
        failures.append((shape, index, vshape, f"{type(e).__name__}: {e}"))
        np.testing.assert_array_equal(a.numpy(), np.zeros(shape))  # nothing written

# the same values in a binary op broadcast fine, so they are not invalid jix operands
b = jix.compact(np.zeros((2, 3)))
print("binary op b[1] + ones((1, 3)) shape:", (b[1] + np.ones((1, 3))).shape)

assert not failures, f"{len(failures)} case(s) diverge from NumPy: {failures}"
