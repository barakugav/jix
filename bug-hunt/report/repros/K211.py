"""K211: one read of a lazy view over a mutable array is not a snapshot.

`(a + 0).numpy()` takes the array's read lock once per tile, so a concurrent `a[...] = ...` in another
thread lands between two tiles of ONE read, and the result mixes old and new values. A plain
`a.numpy()` (one lock acquisition) is never mixed. Asserts the snapshot behavior, so it fails while
the bug exists.
"""

import threading
import time

import numpy as np

import jix

N = 1 << 20
a = jix.compact(np.zeros(N, dtype=np.int32), mutable=True)
zeros = np.zeros(N, dtype=np.int32)
ones = np.ones(N, dtype=np.int32)

stop = threading.Event()
writes = 0


def writer():
    global writes
    i = 0
    while not stop.is_set():
        a[...] = ones if i % 2 == 0 else zeros
        i += 1
        writes = i
        time.sleep(0.002)


t = threading.Thread(target=writer)
t.start()
add_mixed = plain_mixed = reads = 0
t0 = time.monotonic()
try:
    while time.monotonic() - t0 < 20 and add_mixed == 0:
        s = (a + 0).numpy()
        if (s != s[0]).any():
            add_mixed += 1
            print(f"(a + 0) mixed: {(s == 0).sum()} zeros, {(s == 1).sum()} ones")
        p = a.numpy()
        if (p != p[0]).any():
            plain_mixed += 1
        reads += 1
finally:
    stop.set()
    t.join()
print(f"{reads} read rounds, {writes} writes: (a + 0) mixed {add_mixed}, a mixed {plain_mixed}")
assert plain_mixed == 0
assert add_mixed == 0, "one (a + 0).numpy() mixed data from before and after a concurrent write"
