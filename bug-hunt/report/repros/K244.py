"""K244 (run 2026-12-25-fixcheck-1): since #134 (c42b5a3) a read holds the read lock of every
mutable array in its tree for the whole read, including while jix.write_array calls the
file-like's write() for a NON-compact source (a lazy view, a mutable Plain). A write() that writes
the source's mutable array then waits for its own read lock forever; one that reads it deadlocks
as soon as another thread is queued to write it. Before #134 these all finished.

Asserts the CORRECT behavior (every case finishes), so it fails while the bug exists. Each case
runs in a child process with a timeout. The two 'ctl' cases are controls that pass either way.
Run with .venv/bin/python.
"""

import subprocess
import sys

PRELUDE = r"""
import io, threading, time, jix, numpy as np
a = jix.compact(np.arange(1000.0), mutable=True)
p = a.plain(mutable=True)
"""
TEMPLATE = r"""
src = {src}
class W(io.BytesIO):
    done = False
    def write(self, b):
        if not W.done:
            W.done = True
            {stmt}
            print("callback done", flush=True)
        return super().write(b)
jix.write_array(src, W())
print("OK", flush=True)
"""
QUEUED_WRITER = (
    "t = threading.Thread(target=lambda: a.__setitem__(0, -1.0)); t.start(); time.sleep(0.3); a.numpy(); W.t = t"
)
CASES = {
    "lazy a + 0, write() does a[0] = 10": ("a + 0", "a[0] = 10"),
    "lazy a[2:], write() does a[0] = 10": ("a.slice((slice(2, None),))", "a[0] = 10"),
    "mutable Plain p, write() does p[0] = 10": ("p", "p[0] = 10"),
    "lazy a + 0, write() reads a.numpy() while a[0] = -1 is queued": ("a + 0", QUEUED_WRITER),
    "ctl: lazy a + 0, write() reads a.numpy() (no writer)": ("a + 0", "a.numpy()"),
    "ctl: immutable b = a.plain(), write() does a[0] = 10": ("a.plain()", "a[0] = 10"),
}

failed = []
for name, (src, stmt) in CASES.items():
    code = PRELUDE + TEMPLATE.format(src=src, stmt=stmt)
    try:
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=15, check=False)
        ok = r.returncode == 0 and r.stdout.strip().endswith("OK")
        msg = f"exit {r.returncode}: {r.stdout.strip()!r} {r.stderr.strip()[-300:]}"
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        ok, msg = False, f"TIMEOUT after 15 s (deadlock), stdout so far: {out.strip()!r}"
    print(f"{name:62s} {'PASS' if ok else 'FAIL'}  {msg}", flush=True)
    if not ok:
        failed.append(name)

print("FAILED:", failed)
assert not failed, f"{len(failed)} case(s) deadlocked or failed: {failed}"
