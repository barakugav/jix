"""K245 (K207 residual): jix.write_array to a Python file-like keeps the read lock of a mutable
array across the Python write() callbacks, so a write() that touches the array hangs.

- The compact path (archive/array.rs:363-378) holds the StorageVariantRef read guard across every
  Write::write. Since #134 the non-compact path (lazy views, mutable plain) holds a lock scope
  over every lock in the source tree for the whole compact_into_builder (array/compact.rs:183),
  which also streams the blocks to the writer, so the residual now reaches lazy views of `a` too.
- A write() that only READS the array hangs as soon as another thread waits to write it
  (std's RwLock is writer-preferring on Linux: the reentrant read queues behind the writer,
  which waits for the outer read guard this thread holds).

Each case runs in a child process with a timeout. The script asserts the CORRECT behavior:
every non-control case finishes (a callback may raise instead of completing), so it fails
(exit 1) while the bug exists. Controls are expected to pass today.

Run: .venv/bin/python bug-hunt/report/repros/K245.py
"""

import subprocess
import sys
import tempfile

PRELUDE = r"""
import io, threading, time
import numpy as np
import jix
rng = np.random.default_rng(0)
data = rng.standard_normal(100_000)   # ~800 KB of incompressible data: many write() calls
a = jix.compact(data, mutable=True)

def try_(what, f):
    try:
        f()
        print(what, "ok", flush=True)
    except Exception as e:
        print(what, "raised", type(e).__name__, e, flush=True)

def make_writer(callback):
    class W(io.BytesIO):
        done = False
        def write(self, b):
            if not W.done:
                W.done = True
                callback()
            return super().write(b)
    return W()

def queue_writer():
    # Another thread that waits for the write lock of `a` (any concurrent a[...] = v)
    def c():
        a[1] = 5.0
        print("C done", flush=True)
    t = threading.Thread(target=c, daemon=True)
    t.start()
    time.sleep(0.3)  # C is now queued for the write lock
    return t
"""

CASES = {
    # The hunter's read-only case: the callback only reads `a`, another thread is queued to write.
    "compact_cb_read_queued_writer": r"""
def cb():
    queue_writer()
    try_("callback a.numpy()", lambda: a.numpy())
jix.write_array(a, make_writer(cb))
print("OK", flush=True)
""",
    # The mutating case (the residual KNOWN calls documented).
    "compact_cb_write": r"""
def cb():
    try_("callback a[0] = 1", lambda: a.__setitem__(0, 1.0))
jix.write_array(a, make_writer(cb))
print("OK", flush=True)
""",
    # NEW since #134: a lazy view of `a` is written through compact_into_builder, which now holds
    # a's read lock (lock scope) while it streams blocks to the Python writer.
    "lazy_cb_write": r"""
def cb():
    try_("callback a[0] = 1", lambda: a.__setitem__(0, 1.0))
jix.write_array(a * 2.0, make_writer(cb))
print("OK", flush=True)
""",
    "lazy_cb_read_queued_writer": r"""
def cb():
    queue_writer()
    try_("callback a.numpy()", lambda: a.numpy())
jix.write_array(a * 2.0, make_writer(cb))
print("OK", flush=True)
""",
    # NEW since #134: a mutable plain array also takes the non-compact path.
    "plain_cb_write": r"""
p = a.plain(mutable=True)
def cb():
    try_("callback p[0] = 1", lambda: p.__setitem__(0, 1.0))
jix.write_array(p, make_writer(cb))
print("OK", flush=True)
""",
    # A logging-style callback that reads a DIFFERENT array of the same expression tree.
    "lazy_two_arrays_cb_read_queued_writer": r"""
b = jix.compact(data, mutable=True)
def cb():
    def c():
        b[1] = 5.0
        print("C done", flush=True)
    t = threading.Thread(target=c, daemon=True); t.start(); time.sleep(0.3)
    try_("callback b.numpy()", lambda: b.numpy())
jix.write_array(a + b, make_writer(cb))
print("OK", flush=True)
""",
    # Controls
    "ctl_compact_cb_read_no_writer": r"""
def cb():
    try_("callback a.numpy()", lambda: a.numpy())
jix.write_array(a, make_writer(cb))
print("OK", flush=True)
""",
    "ctl_immutable_lazy_cb_read": r"""
im = jix.compact(data)
def cb():
    try_("callback im.numpy()", lambda: im.numpy())
jix.write_array(im * 2.0, make_writer(cb))
print("OK", flush=True)
""",
    "ctl_compact_writer_after_write_array": r"""
jix.write_array(a, io.BytesIO())
a[0] = 1.0
print("OK", flush=True)
""",
}


def run(name, body, timeout=15):
    # Run from an empty directory: the repo root would put the Rust crate dir `jix/` on sys.path
    with tempfile.TemporaryDirectory() as cwd:
        try:
            r = subprocess.run(
                [sys.executable, "-c", PRELUDE + body],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=cwd,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            out = out.strip().replace("\n", " | ")
            return False, f"TIMEOUT after {timeout}s (deadlock); stdout so far: {out!r}"
    out = r.stdout.strip().replace("\n", " | ")
    ok = r.returncode == 0 and r.stdout.strip().endswith("OK")
    return ok, f"exit {r.returncode}: {out} {r.stderr.strip()[-300:]}"


failed = []
for name, body in CASES.items():
    ok, msg = run(name, body)
    print(f"{name:40s} {'PASS' if ok else 'FAIL'}  {msg}", flush=True)
    if not ok and not name.startswith("ctl_"):
        failed.append(name)

if failed:
    print("FAILED:", ", ".join(failed))
    sys.exit(1)
print("all cases finished")
