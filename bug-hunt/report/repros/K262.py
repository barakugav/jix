"""K262 (run 2026-12-25-fixcheck-2): the K195 fix is incomplete on 32-bit builds.

jix-py/src/util.rs:46-53 rejects a slice bound that PySlice_Unpack clamped to Py_ssize_t::MAX
only when `raw.extract::<i64>()` fails. Py_ssize_t is i32 on the shipped x86 / armv7 wheels, so a
bound in [2**31, 2**63) is clamped to 2**31 - 1 == the dim length, extracts fine as i64, and is
accepted by parse_basic_index (jix-py/src/ops/shape_ops.rs:341-358) as start == len / stop == len.

This repro asserts the CORRECT behavior (IndexError for every bound past the dim length on a dim
of length sys.maxsize). On a 64-bit build only 2**63 and up lie past sys.maxsize, so it passes
there; on a 32-bit build (sys.maxsize == 2**31 - 1) it FAILS while the bug exists.

Part 2 checks the CPython fact the bug rests on, on this interpreter: PySlice_Unpack silently
clamps an out-of-range bound to PY_SSIZE_T_MAX (it does not raise), so a clamped bound is
indistinguishable from an explicit sys.maxsize unless the raw Python int is compared against
Py_ssize_t (not i64).

Run: .venv/bin/python -I bug-hunt/report/repros/K262.py
"""

import ctypes
import sys

import numpy as np

import jix

n = sys.maxsize
print(f"sys.maxsize = {n} ({8 * ctypes.sizeof(ctypes.c_ssize_t)}-bit Py_ssize_t)")

# --- Part 2: PySlice_Unpack clamps out-of-range bounds to PY_SSIZE_T_MAX -------------------------
unpack = ctypes.pythonapi.PySlice_Unpack
unpack.argtypes = [ctypes.py_object] + [ctypes.POINTER(ctypes.c_ssize_t)] * 3
unpack.restype = ctypes.c_int
for s in [slice(n + 1, None), slice(0, n + 1), slice(2**100, 2**100)]:
    st, sp, stp = ctypes.c_ssize_t(), ctypes.c_ssize_t(), ctypes.c_ssize_t()
    rc = unpack(s, ctypes.byref(st), ctypes.byref(sp), ctypes.byref(stp))
    print(f"PySlice_Unpack({s}) -> rc={rc} start={st.value} stop={sp.value}")
    assert rc == 0
    if s.start is not None and s.start > n:
        assert st.value == n, "start is clamped to PY_SSIZE_T_MAX"
    if s.stop is not None and s.stop > n:
        assert sp.value == n, "stop is clamped to PY_SSIZE_T_MAX"

# --- Part 1: out-of-range bounds on a dim of length sys.maxsize must raise -----------------------
b = jix.broadcast(jix.asarray(np.zeros(1, np.uint8)), (n,))
bounds = sorted({n + 1, n + 2, 2**31, 2**32, 2**40, 2**62, 2**63 - 1, 2**63, 2**100})
bounds = [x for x in bounds if x > n]
accepted = []
for bound in bounds:
    for s in [slice(bound, None), slice(0, bound), slice(5, bound)]:
        for how, f in [("jix.slice", lambda s=s: jix.slice(b, (s,))), ("__getitem__", lambda s=s: b[s])]:
            try:
                shape = f().shape
            except IndexError:
                continue
            accepted.append((how, s, shape))
for x in accepted:
    print("BUG: out-of-bounds slice accepted:", x)
# The in-range edge cases keep working
assert jix.slice(b, (slice(n, None),)).shape == (0,)
assert jix.slice(b, (slice(5, n),)).shape == (n - 5,)
assert not accepted, f"{len(accepted)} out-of-bounds slices accepted on a dim of length sys.maxsize"
print(f"OK: all {len(bounds) * 6} out-of-bounds slices raised IndexError")
