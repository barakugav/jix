"""K242 (run 2026-12-25-fixcheck-1): since #134 a read holds the read locks of every mutable array
in its tree, taken one at a time in tree order, for the whole read; `a[...] = b` takes b's read
lock before a's write lock. With std's writer-preferring RwLock, ordinary threads on two mutable
arrays deadlock.

Asserts the CORRECT behavior: no scenario deadlocks. Each scenario runs in a child process; a
heartbeat there reports DEADLOCK (exit 3) when no worker thread progressed for 4 s. Run with
.venv/bin/python.
"""

import subprocess
import sys

PRELUDE = r"""
import os, sys, threading, time
import numpy as np
import jix
a = jix.compact(np.zeros(16), mutable=True)
b = jix.compact(np.zeros(16), mutable=True)
counts = {}
def loop(name, f):
    counts[name] = 0
    def run():
        k = 0
        while True:
            f(k)
            k += 1
            counts[name] = k
    threading.Thread(target=run, daemon=True).start()
def heartbeat(total):
    last, stall, t0 = None, 0, time.time()
    while time.time() - t0 < total:
        time.sleep(1)
        snap = dict(counts)
        stall = stall + 1 if snap == last else 0
        last = snap
        if stall >= 4:
            print("DEADLOCK after", round(time.time() - t0), "s, iterations", snap, flush=True)
            os._exit(3)
    print("no deadlock in", total, "s, iterations", dict(counts), flush=True)
    os._exit(0)
"""

SCENARIOS = {
    "(a+b).numpy() | (b+a).numpy() | a[0]=k | b[0]=k": r"""
loop("(a + b).numpy()", lambda k: (a + b).numpy())
loop("(b + a).numpy()", lambda k: (b + a).numpy())
loop("a[0] = k", lambda k: a.__setitem__(0, float(k)))
loop("b[0] = k", lambda k: b.__setitem__(0, float(k)))
heartbeat(30)
""",
    "(a+b).numpy() | a[...]=b | b[0]=k": r"""
loop("(a + b).numpy()", lambda k: (a + b).numpy())
loop("a[...] = b", lambda k: a.__setitem__(..., b))
loop("b[0] = k", lambda k: b.__setitem__(0, float(k)))
heartbeat(30)
""",
    # control: no read holds two locks
    "control: (a+1).numpy() | (b+1).numpy() | a[0]=k | b[0]=k": r"""
loop("(a + 1).numpy()", lambda k: (a + 1).numpy())
loop("(b + 1).numpy()", lambda k: (b + 1).numpy())
loop("a[0] = k", lambda k: a.__setitem__(0, float(k)))
loop("b[0] = k", lambda k: b.__setitem__(0, float(k)))
heartbeat(15)
""",
}

failed = []
for name, body in SCENARIOS.items():
    r = subprocess.run(
        [sys.executable, "-I", "-c", PRELUDE + body], capture_output=True, text=True, timeout=120, check=False
    )
    print(f"{name:58s} exit {r.returncode}: {r.stdout.strip()} {r.stderr.strip()[-300:]}", flush=True)
    if r.returncode != 0:
        failed.append(name)
assert not failed, f"deadlocked: {failed}"
