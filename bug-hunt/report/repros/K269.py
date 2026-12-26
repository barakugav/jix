# K269 (run 2026-12-25-scan-135-1): since #134 every read of a view locks EVERY mutable array of
# the view, also those its region never reads, so one s[i, 0] of a stack of n mutable arrays costs
# O(n) and a row loop costs O(n^2).
#
# Asserts the correct behavior (a single-element read costs the same whatever the number of
# untouched mutable arrays), so it fails while the bug exists.
# Run: .venv/bin/python bug-hunt/report/repros/K269.py
import time

import numpy as np

import jix

READS = 300


def per_read(n, mutable):
    arrs = [jix.compact(np.zeros(4, dtype=np.int32), mutable=mutable) for _ in range(n)]
    s = jix.stack(arrs)
    for i in range(min(READS, n)):  # warm up
        s[i % n, 0]
    t = time.perf_counter()
    for i in range(READS):
        assert s[i % n, 0] == 0
    return (time.perf_counter() - t) / READS


res = {}
for n in (16, 4096):
    for mutable in (False, True):
        res[n, mutable] = per_read(n, mutable)
        print(f"stack of {n:5d} arrays, mutable={mutable!s:5}: {res[n, mutable] * 1e6:9.1f} us per s[i, 0]")

ratio = res[4096, True] / res[16, True]
ratio_immutable = res[4096, False] / res[16, False]
print(f"4096 / 16 per-read ratio: mutable {ratio:.1f}x, immutable {ratio_immutable:.1f}x")
assert ratio < 8, f"s[i, 0] of a stack of 4096 mutable arrays is {ratio:.1f}x slower than of 16"
