"""K236 (run 2026-12-11-scan-129-6), Python side of the same design: jix walks and rebuilds a
struct dtype once per field PATH, not once per distinct sub-dtype, so a dtype whose zero-sized
sub-dtypes are shared blows up exponentially. Here a NumPy dtype (Zk = struct{a: Z(k-1),
b: Z(k-1)}, Z0 = np.dtype([])) with a 1-byte element: dtype_from_numpy (jix-py/src/dtype.rs:103-216)
converts 2^k paths and new_struct's check_fields re-walks every subtree for nesting_depth.

Asserts the CORRECT behavior (converting a 1-byte, 2k+2-node dtype is cheap), so it fails while
the bug exists. Run: .venv/bin/python bug-hunt/report/repros/K236.py
"""

import time

import numpy as np

import jix


def main():
    k = 16
    z = np.dtype([])
    for _ in range(k):
        z = np.dtype([("a", z), ("b", z)])
    top = np.dtype([("v", np.uint8), ("z", z)])
    x = np.zeros(2, dtype=top)
    t = time.perf_counter()
    a = jix.asarray(x)
    elapsed = time.perf_counter() - t
    print(f"k={k}: numpy itemsize {top.itemsize}, jix.asarray -> shape {a.shape} in {elapsed:.3f}s")
    assert elapsed < 0.1, f"jix.asarray of a 1-byte struct dtype took {elapsed:.3f}s"


if __name__ == "__main__":
    main()
