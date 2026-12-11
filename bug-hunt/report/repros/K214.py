"""K214: a.compact(), jix.write_array(a, ...) of a mutable PLAIN array, and b[...] = a with b a
mutable compact array, are not snapshots of a mutable array `a` that another thread writes.

The writer thread rewrites the whole of `a` to one constant per write (a[...] = k, atomic under
the write lock), so every snapshot of `a` holds exactly one distinct value. numpy() and
copy.copy() are snapshots (controls); the three operations above read `a` one chunk (one lock
acquisition) at a time and mix values from several writes.

Asserts the CORRECT (snapshot) behavior, so it fails while the bug exists.
Run: .venv/bin/python bug-hunt/report/repros/K214.py
"""

import copy
import os
import tempfile
import threading
import time

import numpy as np

import jix

N = 1 << 16
PARAMS = {"block_shape": [1024], "read_size": (4096, 4096)}
BUDGET = 2.0


def make(kind):
    if kind == "compact":
        return jix.compact(np.zeros(N), params=PARAMS, mutable=True)
    return jix.compact(np.zeros(N), params=PARAMS).plain(mutable=True)


def race(kind, op):
    a = make(kind)
    b = jix.compact(np.zeros(N), params=PARAMS, mutable=True)
    tmp = tempfile.mkdtemp()
    stop = threading.Event()
    writes = [0]

    def writer():
        k = 1
        while not stop.is_set():
            a[...] = float(k)
            writes[0] += 1
            k += 1

    t = threading.Thread(target=writer)
    t.start()
    while writes[0] == 0:
        time.sleep(0.001)
    copies, torn = 0, None
    deadline = time.time() + BUDGET
    try:
        while time.time() < deadline:
            if op == "numpy":
                v = a.numpy()
            elif op == "copy.copy":
                v = copy.copy(a).numpy()
            elif op == "compact":
                v = a.compact().numpy()
            elif op == "write_array":
                p = os.path.join(tmp, f"x{copies}.jix")
                jix.write_array(a, p)
                v = jix.read_array(p).numpy()
            elif op == "b[...] = a":
                b[...] = a
                v = b.numpy()
            copies += 1
            u = np.unique(v)
            if u.size != 1:
                torn = u
                break
    finally:
        stop.set()
        t.join()
    if torn is None:
        print(f"{kind:8s} {op:12s}: {copies} copies, none torn ({writes[0]} writes)")
    else:
        print(f"{kind:8s} {op:12s}: copy #{copies} torn: {torn.size} distinct values, e.g. {torn[:5]}")
    return torn is None


def main():
    cases = [
        # (kind, op, is_a_snapshot_today)
        ("compact", "numpy", True),
        ("compact", "copy.copy", True),
        ("compact", "write_array", True),
        ("plain", "numpy", True),
        ("plain", "copy.copy", True),
        ("compact", "compact", False),
        ("plain", "compact", False),
        ("plain", "write_array", False),
        ("compact", "b[...] = a", False),
        ("plain", "b[...] = a", False),
    ]
    failed = []
    for kind, op, _ in cases:
        if not race(kind, op):
            failed.append(f"{kind} {op}")
    assert not failed, f"not snapshots of a mutable array under a concurrent writer: {failed}"


if __name__ == "__main__":
    main()
