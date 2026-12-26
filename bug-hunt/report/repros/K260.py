"""K260 repro: a NumPy struct dtype with field titles is accepted by jix, but the titles are dropped.

Asserts the CORRECT behavior, so it fails while the bug exists. jix's own struct test module
(jix-py/python/tests/test_struct_dtype.py) states the contract: a layout jix accepts must round
trip with an equal dtype (`_assert_same`), and a layout it cannot keep must be rejected (padding,
zero-sized fields, fields out of offset order - the K219 fix). A titled struct must therefore
either keep its dtype through asarray / compact, or be rejected with ValueError / TypeError.

Run: .venv/bin/python bug-hunt/report/repros/K260.py
"""

import numpy as np

import jix

T = np.dtype([(("Title A", "a"), "<i4"), (("Title B", "b"), "<f4")])
xt = np.zeros(2, T)
xt["a"] = [1, 2]
xt["b"] = [0.5, 1.5]

failures = []


def check(label, make):
    try:
        a = make()
    except (ValueError, TypeError) as e:
        print(f"ok   {label}: rejected ({type(e).__name__}: {e})")
        return
    out = a.numpy()
    res = (a.dtype == T, out.dtype == T, out.tobytes() == xt.tobytes())
    print(
        f"{'ok  ' if all(res) else 'FAIL'} {label}: dtype==T {res[0]}, numpy().dtype==T {res[1]}, "
        f"bytes equal {res[2]}; got dtype {a.dtype}"
    )
    if not all(res):
        failures.append(label)


check("asarray(xt)", lambda: jix.asarray(xt))
check("asarray(xt, dtype=T)", lambda: jix.asarray(xt, dtype=T))
check("compact(xt)", lambda: jix.compact(xt))
check("compact(xt, dtype=T)", lambda: jix.compact(xt, dtype=T))
check("asarray(xt, dtype=T).compact()", lambda: jix.asarray(xt, dtype=T).compact())

# Consequences of the dropped titles on an accepted array.
try:
    c = jix.compact(xt)
except (ValueError, TypeError):
    c = None
if c is not None:
    for label, f in [
        ("compact(xt).numpy()['Title B'] (title access works on xt)", lambda: c.numpy()["Title B"].tolist()),
        ("compact(xt).numpy(out=np.empty_like(xt))", lambda: c.numpy(out=np.empty_like(xt)).tolist()),
        ("np.array_equal(asarray(xt).numpy(), xt)", lambda: np.array_equal(jix.asarray(xt).numpy(), xt)),
    ]:
        try:
            print(f"ok   {label}: {f()}")
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {label}: {type(e).__name__}: {e}")
            failures.append(label)

assert not failures, f"titled struct dtype accepted but not preserved: {failures}"
print("PASS")
