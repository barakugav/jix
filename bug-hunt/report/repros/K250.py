"""K250: the TypeError raised by in-place operators (`a += b`, ...) recommends
`a[...] = a op b` to mutate an array, but `__setitem__` always rejects that statement on a
mutable array with ValueError ("depends on this array").

Asserts the CORRECT behavior: every `a[...] = ...` statement that the hint suggests, run on a
mutable array, must succeed and give `a op b`. Fails while the hint names a form that raises.
Robust to either fix (change the message, or make `a[...] = a op b` work).
"""

import operator
import re

import numpy as np

import jix

OPS = {
    "+": (operator.iadd, operator.add),
    "-": (operator.isub, operator.sub),
    "*": (operator.imul, operator.mul),
    "//": (operator.ifloordiv, operator.floordiv),
    "%": (operator.imod, operator.mod),
    "&": (operator.iand, operator.and_),
    "|": (operator.ior, operator.or_),
    "^": (operator.ixor, operator.xor),
    "<<": (operator.ilshift, operator.lshift),
    ">>": (operator.irshift, operator.rshift),
}

failures = []
for op, (iop, bop) in OPS.items():
    data = np.arange(1, 5, dtype=np.int64)
    a = jix.compact(data, mutable=True)
    try:
        iop(a, 1)
        failures.append(f"{op}=: did not raise")
        continue
    except TypeError as e:
        msg = str(e)
    if op == "+":
        print("hint:", msg)
    snippets = [s for s in re.findall(r"`([^`]*)`", msg) if s.startswith("a[")]
    for snippet in snippets:
        a = jix.compact(data, mutable=True)
        ns = {"a": a, "b": 1, "jix": jix, "np": np}
        try:
            exec(snippet, ns)  # noqa: S102
        except Exception as e:  # noqa: BLE001
            failures.append(f"{op}=: suggested `{snippet}` raised {type(e).__name__}: {e}")
            continue
        got = a.numpy()
        want = bop(data, 1)
        if not np.array_equal(got, want):
            failures.append(f"{op}=: suggested `{snippet}` gave {got.tolist()}, want {want.tolist()}")

# the working form, for comparison
a = jix.compact(np.arange(1, 5, dtype=np.int64), mutable=True)
a[...] = (a + 1).plain()
print("a[...] = (a + 1).plain() ->", a.numpy().tolist())

for f in failures:
    print("FAIL", f)
assert not failures, f"{len(failures)} in-place hints name a statement that does not work"
print("OK")
