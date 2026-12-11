"""K227: augmented assignment (`a += x` etc.) on a mutable jix.Array never writes it.

jix.Array defines the binary dunders but no in-place ones (__iadd__, ...), so Python falls back to
`a = a + x`: the name is rebound to a lazy, non-mutable view and the mutable storage (and every
alias of it) is left unchanged, silently.

Asserts the CORRECT behavior: each augmented assignment on a mutable array either updates the
array in place (the same object, visible through an alias) or raises. Exits 1 while the bug exists.
"""

import operator

import numpy as np

import jix

failures = []

# (name, in-place operator, dtype, operand)
CASES = [
    ("+=", operator.iadd, np.float32, 1),
    ("-=", operator.isub, np.float32, 1),
    ("*=", operator.imul, np.float32, 2),
    ("/=", operator.itruediv, np.float32, 2),
    ("//=", operator.ifloordiv, np.int32, 2),
    ("%=", operator.imod, np.int32, 2),
    ("**=", operator.ipow, np.int32, 2),
    ("&=", operator.iand, np.int32, 1),
    ("|=", operator.ior, np.int32, 1),
    ("^=", operator.ixor, np.int32, 1),
    ("<<=", operator.ilshift, np.int32, 1),
    (">>=", operator.irshift, np.int32, 1),
]

for name, iop, dtype, rhs in CASES:
    data = np.full(4, 3, dtype=dtype)
    expected = iop(data.copy(), rhs)  # numpy in-place reference
    a = jix.compact(data, mutable=True)
    alias = a
    try:
        a = iop(a, rhs)  # exactly what `a op= rhs` compiles to
    except Exception as e:  # noqa: BLE001 - raising instead of silently not writing is acceptable
        print(f"{name}: raised {type(e).__name__}: {e} (acceptable)")
        continue
    alias_vals = alias.numpy()
    ok = a is alias and a.mutable and np.array_equal(alias_vals, expected)
    print(
        f"{name}: a is alias={a is alias}, a.mutable={a.mutable}, "
        f"a.numpy()={a.numpy().tolist()}, alias.numpy()={alias_vals.tolist()}, "
        f"numpy in place={expected.tolist()} -> {'OK' if ok else 'FAIL'}"
    )
    if not ok:
        failures.append(name)


# The common pattern: a function updates its argument in place.
def add_one(x):
    x += 1


m = jix.compact(np.zeros(3, dtype=np.int32), mutable=True)
add_one(m)
print("after add_one(m):", m.numpy().tolist(), "(numpy: [1, 1, 1])")
if m.numpy().tolist() != [1, 1, 1]:
    failures.append("add_one(m)")

# After `a += 1`, the name no longer refers to a mutable array.
a = jix.compact(np.zeros(4, dtype=np.float32), mutable=True)
a += 1
try:
    a[0] = 5.0
    print("a[0] = 5.0 after a += 1: ok")
except ValueError as e:
    print("a[0] = 5.0 after a += 1 ->", type(e).__name__, e)
    failures.append("setitem after +=")

# For contrast: the workaround through numpy does update in place.
w = jix.compact(np.zeros(3, dtype=np.int32), mutable=True)
w[...] += 1
print("w[...] += 1 ->", w.numpy().tolist())

if failures:
    print("FAIL:", failures)
    raise SystemExit(1)
print("PASS")
