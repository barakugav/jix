"""K207: write_array / Array.write_to to a Python file-like holds a mutable compact array's read
lock across the Python write() callbacks, and waits for that lock with the GIL held.

Each case runs in a child process with a timeout. A hang (deadlock) is reported as a failure.
The script asserts the CORRECT behavior (every case finishes; a reentrant write may raise instead
of completing), so it fails (exit 1) while the bug exists.

Cases:
  three_threads   - B streams `a` to a file-like whose write() releases the GIL (time.sleep);
                    C runs `a[0] = -1` meanwhile (queues for the write lock, GIL released);
                    A (main thread) runs `a.write_to(io.BytesIO())`: waits for the read lock behind
                    the queued writer WITH THE GIL HELD, so B can never return from write().
  callback_write  - a single thread: the file-like's write() does `a[0] = 10`.
  callback_read   - the file-like's write() does `a.numpy()` while another thread waits to write a.
Controls (expected to pass today):
  ctl_no_writer   - three_threads without C.
  ctl_path        - three_threads, but A writes to a file path (GIL detached).
  ctl_callback_r1 - callback_read without the waiting writer.
"""

import subprocess
import sys
import tempfile

PRELUDE = r"""
import io, os, sys, tempfile, threading, time, jix
a = jix.compact(list(range(1000)), mutable=True)
"""

CASES = {
    "three_threads": r"""
in_cb = threading.Event()
class Slow(io.BytesIO):
    def write(self, b):
        if not in_cb.is_set():
            in_cb.set()
            time.sleep(0.5)  # releases the GIL, like any real I/O
        return super().write(b)
def b():
    a.write_to(Slow()); print("B done", flush=True)
def c():
    a[0] = -1; print("C done", flush=True)
tb = threading.Thread(target=b, daemon=True); tb.start()
in_cb.wait()
tc = threading.Thread(target=c, daemon=True); tc.start()
time.sleep(0.1)
a.write_to(io.BytesIO()); print("A done", flush=True)
tb.join(); tc.join()
assert a[0] == -1
print("OK", flush=True)
""",
    "ctl_no_writer": r"""
in_cb = threading.Event()
class Slow(io.BytesIO):
    def write(self, b):
        if not in_cb.is_set():
            in_cb.set()
            time.sleep(0.5)
        return super().write(b)
def b():
    a.write_to(Slow()); print("B done", flush=True)
tb = threading.Thread(target=b, daemon=True); tb.start()
in_cb.wait()
time.sleep(0.1)
a.write_to(io.BytesIO()); print("A done", flush=True)
tb.join()
print("OK", flush=True)
""",
    "ctl_path": r"""
in_cb = threading.Event()
class Slow(io.BytesIO):
    def write(self, b):
        if not in_cb.is_set():
            in_cb.set()
            time.sleep(0.5)
        return super().write(b)
def b():
    a.write_to(Slow()); print("B done", flush=True)
def c():
    a[0] = -1; print("C done", flush=True)
tb = threading.Thread(target=b, daemon=True); tb.start()
in_cb.wait()
tc = threading.Thread(target=c, daemon=True); tc.start()
time.sleep(0.1)
with tempfile.TemporaryDirectory() as d:
    a.write_to(os.path.join(d, "a.jix")); print("A done", flush=True)
tb.join(); tc.join()
print("OK", flush=True)
""",
    "callback_write": r"""
class W(io.BytesIO):
    done = False
    def write(self, b):
        if not W.done:
            W.done = True
            try:
                a[0] = 10
                print("callback wrote", flush=True)
            except Exception as e:
                print("callback raised", type(e).__name__, e, flush=True)
        return super().write(b)
a.write_to(W())
print("OK", flush=True)
""",
    "callback_read": r"""
started = threading.Event()
class W(io.BytesIO):
    done = False
    def write(self, b):
        if not W.done:
            W.done = True
            tc = threading.Thread(target=c, daemon=True); tc.start()
            time.sleep(0.2)  # c now waits for the write lock
            try:
                a.numpy()
                print("callback read", flush=True)
            except Exception as e:
                print("callback raised", type(e).__name__, e, flush=True)
        return super().write(b)
def c():
    a[1] = 5; print("C done", flush=True)
a.write_to(W())
print("OK", flush=True)
""",
    "ctl_callback_r1": r"""
class W(io.BytesIO):
    done = False
    def write(self, b):
        if not W.done:
            W.done = True
            a.numpy()
            print("callback read", flush=True)
        return super().write(b)
a.write_to(W())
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
            return False, f"TIMEOUT after {timeout}s (deadlock); stdout so far: {out.strip()!r}"
    out = r.stdout.strip().replace("\n", " | ")
    ok = r.returncode == 0 and r.stdout.strip().endswith("OK")
    return ok, f"exit {r.returncode}: {out} {r.stderr.strip()[-300:]}"


failed = []
for name, body in CASES.items():
    ok, msg = run(name, body)
    print(f"{name:16s} {'PASS' if ok else 'FAIL'}  {msg}", flush=True)
    if not ok and not name.startswith("ctl_"):
        failed.append(name)

if failed:
    print("FAILED:", ", ".join(failed))
    sys.exit(1)
print("all cases finished")
