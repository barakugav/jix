"""K263: __setitem__ of an inner-shape dtype array rejects a NumPy value with more than 8 dims.

An array with 8 outer dims and an inner shape (2,) is valid (outer ndim <= NDIM_MAX = 8, inner
ndim <= 4), and its own .numpy() is 9-d (the inner dims are appended as trailing NumPy dims).
Writing that back, m[...] = m.numpy(), is the identity write K221 fixed - but the inner-shape
branch of __setitem__ (jix-py/src/array.rs:964) wraps the value with Operand::from_any first,
which calls plain_from_numpy with the expanded base dtype, so check_ndim(9) raises before the
trailing dims are folded back into the dtype.

Asserts the CORRECT behavior: fails (non-zero exit) while the bug exists.
"""

import numpy as np

import jix

failures = []
cases = [
    ((2,) * 8, (2,)),  # 8 outer + 1 inner
    ((2, 1, 1, 1, 2), (2, 2, 2, 2)),  # 5 outer + 4 inner
    ((2, 3, 1, 1, 1, 1, 2), (2, 2)),  # 7 outer + 2 inner
]
for outer, inner in cases:
    dt = np.dtype([("a", "<i4", inner), ("b", "<i4")])
    src = np.zeros(outer, dt)
    x = jix.dtype_sub_field(jix.asarray(src), "a")
    for kind in ["compact", "plain"]:
        m = jix.compact(x, mutable=True) if kind == "compact" else x.plain(mutable=True)
        assert m.shape == outer, (m.shape, outer)
        v = m.numpy()
        expected = np.arange(v.size, dtype=np.int32).reshape(v.shape)
        label = f"{kind} outer={outer} inner={inner} (value ndim {expected.ndim})"
        # lower-ndim writes work: a scalar
        m[...] = 5
        assert (m.numpy() == 5).all()
        try:
            m[...] = expected
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {label}: m[...] = <{expected.ndim}-d ndarray> raised {type(e).__name__}: {e}")
            failures.append(label)
            continue
        ok = np.array_equal(m.numpy(), expected)
        print(f"{'ok  ' if ok else 'FAIL'} {label}: write {'matches' if ok else 'MISMATCH'}")
        if not ok:
            failures.append(label)
        # the identity write at the heart of K221
        m[...] = m.numpy()
        assert np.array_equal(m.numpy(), expected)

if failures:
    raise SystemExit(f"{len(failures)} failing case(s): {failures}")
print("all cases pass")
