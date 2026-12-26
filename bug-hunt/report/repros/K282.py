"""K282: a small read of a Compact / CompactMmap array (a[0], item(), numpy of <= 512 bytes) keeps
the GIL while it decompresses whole blocks, so every other Python thread stalls for a full block
decode. The class docstring (jix-py/src/array.rs:174-175) promises reads release the GIL while
decompressing.

Asserts the CORRECT behavior (another Python thread makes progress during the decode), so it fails
while the bug exists. Run: .venv/bin/python bug-hunt/report/repros/K282.py
"""

import itertools
import os
import sys
import tempfile
import threading
import time

import numpy as np

import jix

sys.setswitchinterval(0.0005)
N = 1024 * 1024  # 1 Mi f64 = 8 MiB, one block
x = np.random.default_rng(0).standard_normal(N)
a = jix.compact(x, params={"block_shape": [N]})
print("block_shape", a.block_shape)


def ticks_during(fn, reps=3):
    stop = False
    ticks = []

    def spinner():
        while not stop:
            ticks.append(time.perf_counter())

    t = threading.Thread(target=spinner)
    t.start()
    time.sleep(0.05)
    spans = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        spans.append((t0, time.perf_counter()))
    stop = True
    t.join()
    # Longest stretch of the call during which the other thread never ran: about the whole call
    # if the GIL was held through the block decode, about the switch interval if it was released.
    res = []
    for t0, t1 in spans:
        pts = [t0] + [tk for tk in ticks if t0 <= tk <= t1] + [t1]
        gap = max(b - a for a, b in itertools.pairwise(pts))
        res.append((round((t1 - t0) * 1e3, 1), round(gap * 1e3, 1)))
    return res


results = {}
results["compact a[0]"] = ticks_during(lambda: a[0])
results["compact a.numpy(slice(0, 64))"] = ticks_during(lambda: a.numpy(slice(0, 64)))
results["compact a[0:1].item()"] = ticks_during(lambda: a[0:1].reshape(()).item())
results["compact a.numpy(slice(0, 600)) (detached, control)"] = ticks_during(lambda: a.numpy(slice(0, 600)))

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "a.jix")
    jix.write_array(a, path)
    m = jix.read_array(path, mmap=True)
    print("mmap block_shape", m.block_shape)
    results["mmap a[0]"] = ticks_during(lambda m=m: m[0])
    del m

for k, v in results.items():
    print(f"{k:55s} (call ms, longest stall of the other thread ms): {v}")

# The switch interval is 0.5 ms; a decode of an 8 MiB block takes ~100 ms in a debug build.
stalled = {k: v for k, v in results.items() if any(gap > 10.0 for _, gap in v)}
assert not stalled, f"another Python thread was frozen for (almost) the whole block decode: {stalled}"
print("OK")
