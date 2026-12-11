"""K226: no-op shortcuts of Python ops hand back the mutable input itself (or a new Array over the
same lock storage), so the op's "result" is a writable alias of the source; the same op on another
dtype / shape returns a read-only lazy view.

Asserts the documented behavior ("Lazy views of a mutable array, such as `a + 1`, are not
mutable", Array.mutable docstring; shape ops and floor/ceil/round document "A lazy view"):
the result of an op on a mutable array is not mutable, so `r[...] = v` raises instead of
silently writing into the source. Fails while the bug exists.

Excluded as intended: jix.asarray(a, dtype=a.dtype) / jix.cast(a, a.dtype), pinned mutable by
jix-py/python/tests/test_mutable.py::test_same_storage_is_mutable.
"""

import numpy as np

import jix


def fresh(dtype, shape=(2, 3)):
    n = int(np.prod(shape))
    return jix.compact(np.arange(n, dtype=dtype).reshape(shape), mutable=True)


# (name, dtype, shape, op, doc of the op's result)
CASES = [
    # documented as a lazy view
    ("jix.floor(a)", np.int32, (2, 3), lambda a: jix.floor(a), "Returns: A lazy view"),
    ("jix.ceil(a)", np.int32, (2, 3), lambda a: jix.ceil(a), "Returns: A lazy view"),
    ("jix.round(a)", np.int32, (2, 3), lambda a: jix.round(a), "Returns: A lazy view"),
    ("a.clamp()", np.int32, (2, 3), lambda a: a.clamp(), "lazy view"),
    ("a.reshape(a.shape)", np.int32, (2, 3), lambda a: a.reshape(a.shape), "lazy view"),
    ("a.broadcast(a.shape)", np.int32, (2, 3), lambda a: a.broadcast(a.shape), "lazy view"),
    ("a.squeeze()", np.int32, (2, 3), lambda a: a.squeeze(), "lazy view"),
    ("a.permute_dims([0, 1])", np.int32, (2, 3), lambda a: a.permute_dims([0, 1]), "lazy view"),
    ("a.T (1-d)", np.int32, (6,), lambda a: a.T, "lazy view"),
    ("a.flatten() (1-d)", np.int32, (6,), lambda a: a.flatten(), "lazy view"),
    ("a.flip(())", np.int32, (2, 3), lambda a: a.flip(()), "lazy view"),
    ("a.roll(0, 0)", np.int32, (2, 3), lambda a: a.roll(0, 0), "lazy view"),
    ("a.tile(1)", np.int32, (2, 3), lambda a: a.tile(1, 0), "lazy view"),
    ("a.repeat(1)", np.int32, (2, 3), lambda a: a.repeat(1, 0), "lazy view"),
    ("a.insert_dim(())", np.int32, (2, 3), lambda a: a.insert_dim(()), "lazy view"),
    ("jix.concat([a])", np.int32, (2, 3), lambda a: jix.concat([a]), "lazy view"),
    # documented as returning the same object
    ("+a", np.int32, (2, 3), lambda a: +a, "doc: returns the array itself"),
    ("abs(a) uint8", np.uint8, (2, 3), lambda a: abs(a), "doc: the same object"),
    ("a.real (int)", np.int32, (2, 3), lambda a: a.real, "doc: returned as is"),
    ("jix.byteswap(a) uint8", np.uint8, (2, 3), lambda a: jix.byteswap(a), "doc: the same object"),
    ("jix.where(True, a, 0)", np.int32, (2, 3), lambda a: jix.where(True, a, 0), "doc: operand returned"),
]

failures = []
for name, dtype, shape, op, doc in CASES:
    a = fresh(dtype, shape)
    before = a.numpy().copy()
    r = op(a)
    if r.mutable:
        idx = (0,) * len(shape)
        r[idx] = 99
        after = a.numpy()
        print(
            f"BUG  {name:26s} [{doc}] r is a: {r is a!s:5s} r.mutable: True; a{list(idx)}: {before[idx]} -> {after[idx]}"
        )
        failures.append(name)
    else:
        print(f"ok   {name:26s} r.mutable: False")

# Controls: the same ops, when they are not no-ops, are read-only lazy views.
print("--- controls")
print("jix.floor(float32 a).mutable:", jix.floor(fresh(np.float32)).mutable)
a32 = fresh(np.float32)
print("(+float32 a) is a:", (+a32) is a32)
print("abs(int32 a).mutable:", abs(fresh(np.int32)).mutable)
print("2-d a.T.mutable:", fresh(np.int32).T.mutable, " 1-d a.T.mutable:", fresh(np.int32, (6,)).T.mutable)
print("a.reshape((3, 2)).mutable:", fresh(np.int32).reshape((3, 2)).mutable)
print("jix.slice(a, ...).mutable:", jix.slice(fresh(np.int32), ...).mutable)
print(
    "jix.cast(a, a.dtype).mutable (intended, test_same_storage_is_mutable):",
    jix.cast(fresh(np.int32), np.int32).mutable,
)
try:
    t = fresh(np.int32).T
    t[0, 0] = 1
    print("2-d a.T setitem: no error")
except ValueError as e:
    print("2-d a.T setitem -> ValueError:", e)

assert not failures, f"{len(failures)} op results are mutable aliases of their input: {failures}"
