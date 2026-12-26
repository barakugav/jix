"""K230 (run 2026-12-11-scan-129-5): a[i] = v on a mutable compact array costs time proportional
to the number of blocks of the array, because every Compact write calls BlockTable::shrink_data,
which sums the lengths of all block locations (jix/src/storage/block.rs:438-448).

Asserts the expected behavior (a one-element write costs about the same whatever the array size,
like a one-element read), so it fails while the bug exists. Wall-clock timing: min over batches,
3x margin.
"""

import sys
import time

import numpy as np

import jix

BLOCK = 16


def per_set_us(a, n, batches=5, per=100):
    a[0] = 1  # warm up
    best = float("inf")
    for b in range(batches):
        t = time.perf_counter()
        for i in range(per):
            k = b * per + i
            a[(k * 7919) % n] = k
        best = min(best, (time.perf_counter() - t) * 1e6 / per)
    return best


def per_get_us(a, n, count=500):
    t = time.perf_counter()
    for k in range(count):
        a[(k * 7919) % n]
    return (time.perf_counter() - t) * 1e6 / count


def main():
    res = {}
    for n in (1 << 14, 1 << 22):
        a = jix.compact(np.zeros(n, "i4"), params={"block_shape": [BLOCK]}, mutable=True)
        s = per_set_us(a, n)
        g = per_get_us(a, n)
        assert int(a[(499 * 7919) % n]) == 499  # the data stays correct
        res[n] = s
        print(f"n={n:>8} nblocks={n // BLOCK:>7}: per-set={s:9.2f} us  per-get(a[i])={g:7.2f} us")
    small, large = res[1 << 14], res[1 << 22]
    print(f"set ratio large/small = {large / small:.1f}x")
    if large < 3.0 * small:
        print("PASS")
        return 0
    print(f"FAIL: a one-element write on a {(1 << 22) // BLOCK}-block array is {large / small:.1f}x slower")
    return 1


if __name__ == "__main__":
    sys.exit(main())
