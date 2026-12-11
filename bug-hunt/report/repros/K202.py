"""K202 Python reachability: a[...] = x[:, ::2] takes the __setitem__ fast path
(jix-py/src/array.rs:976-985 -> assign_ndarray_ptr -> StridedBuf::from_raw_parts), which builds a
&[u8] over x[:, ::2]'s whole span, i.e. over x[:, 1::2] too, with the GIL detached. Another
Python thread writes x[:, 1::2] at the same time (numpy releases the GIL for large copies).
This script cannot observe the UB (values are correct); it shows the API accepts the pattern
and that both run concurrently. The Rust repro under Miri is the UB evidence.
"""

import threading

import numpy as np

import jix

ROWS, COLS = 64, 8192
x = np.arange(ROWS * COLS, dtype=np.int32).reshape(ROWS, COLS)
even, odd = x[:, ::2], x[:, 1::2]
expected = even.copy()
a = jix.compact(np.zeros((ROWS, COLS // 2), np.int32), mutable=True)
stop = threading.Event()


def writer():
    k = 0
    while not stop.is_set():
        odd[...] = -k  # element-disjoint from `even`, inside its span
        k += 1


t = threading.Thread(target=writer)
t.start()
try:
    for _ in range(50):
        a[...] = even  # fast path: numpy-backed Plain, no may_lock
finally:
    stop.set()
    t.join()

print("shares_memory(even, odd) =", np.shares_memory(even, odd))
assert np.array_equal(a.numpy(), expected)
print("values correct: True")
