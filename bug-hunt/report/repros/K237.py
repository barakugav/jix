"""K237: jix.log accepts base=NaN and returns all-NaN instead of raising ValueError.

Asserts the CORRECT behavior (a NaN base raises ValueError like base=1.0, 0.0, -2.0), so it fails
while the bug exists. Run: .venv/bin/python bug-hunt/report/repros/K237.py
"""

import math

import numpy as np

import jix

x = np.array([0.5, 2.0, 8.0])

# Control: the documented invalid bases raise.
for base in [1.0, 0.0, -0.0, -2.0, float("-inf")]:
    try:
        jix.log(x, base=base)
    except ValueError as e:
        print(f"base {base!r}: ValueError {e}")
    else:
        raise AssertionError(f"control base {base!r} did not raise")

print("math.log(2, nan) =", math.log(2, float("nan")))

failures = []
cases = [
    ("jix.log(x, base=float('nan'))", lambda: jix.log(x, base=float("nan"))),
    ("jix.log(x, base=np.float32('nan'))", lambda: jix.log(x, base=np.float32("nan"))),
    ("jix.log(f32 array, base=nan)", lambda: jix.log(x.astype(np.float32), base=float("nan"))),
    ("jix.log(f16 array, base=nan)", lambda: jix.log(x.astype(np.float16), base=float("nan"))),
    ("jix.log(int array, base=nan)", lambda: jix.log(np.array([1, 2, 8]), base=float("nan"))),
    ("jix.compact(x).log(base=nan)", lambda: jix.compact(x).log(base=float("nan"))),
]
for name, f in cases:
    try:
        r = f()
        out = r.numpy()
    except ValueError as e:
        print(f"OK   {name}: ValueError {e}")
    else:
        print(f"FAIL {name}: no ValueError, result {out!r}")
        failures.append(name)

# For completeness (not asserted): base=inf is a positive number and matches math.log.
print("base inf ->", jix.log(x, base=float("inf")).numpy(), "| math.log(2, inf) =", math.log(2, float("inf")))

assert not failures, f"{len(failures)} case(s) accepted a NaN base: {failures}"
print("all OK")
