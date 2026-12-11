"""K220 (run 2026-12-11-scan-129-4): shares_storage_impl (jix-py/src/misc.rs:41-83) walks every PATH of
the storage DAG instead of every node, so `t[...] = x` (its self-dependency check, array.rs:970) and
jix.shares_storage(x, t) take 2^n steps on a value with n levels of shared sub-expressions, while
reading the same value is linear.

Asserts the CORRECT behavior (the check finishes about as fast as the read), so it fails while the
bug exists. The slow steps run in a subprocess with a timeout: the walk runs inside py.detach and
cannot be interrupted with Ctrl-C (shown at the end with SIGINT).
"""

import signal
import subprocess
import sys
import time

CHILD = r"""
import sys, time
import numpy as np
import jix

n, what = int(sys.argv[1]), sys.argv[2]
a = jix.compact(np.full(4, 2.0), mutable=True)  # any mutable array, so the value may lock
x = a + 0
for _ in range(n):
    x = 0.5 * (x + a / x)  # Newton step for sqrt(2): the previous x is read twice per level
t = jix.compact(np.zeros(4), mutable=True)
print("ready", flush=True)
t0 = time.perf_counter()
if what == "read":
    r = x.numpy()[0]
elif what == "setitem":
    t[...] = x
    r = t.numpy()[0]
elif what == "shares":
    r = jix.shares_storage(x, t)
print(what, n, f"{time.perf_counter() - t0:.4f}", r, flush=True)
"""


def run(n, what, timeout):
    try:
        p = subprocess.run(
            [sys.executable, "-c", CHILD, str(n), what],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd="/tmp",
            check=False,
        )
        lines = p.stdout.strip().splitlines()
        return lines[-1] if p.returncode == 0 else f"exit {p.returncode}: {p.stderr.strip()[-300:]}"
    except subprocess.TimeoutExpired:
        return None


print("scaling (seconds for the step itself):")
for n in (12, 14, 16, 18):
    print(" ", run(n, "read", 60), "|", run(n, "setitem", 120), "|", run(n, "shares", 120), flush=True)

# Ctrl-C does not stop the walk: SIGINT after the value is built, then see whether the child exits.
p = subprocess.Popen(
    [sys.executable, "-c", CHILD, "30", "shares"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd="/tmp"
)
assert p.stdout.readline().strip() == "ready"
time.sleep(1.0)
p.send_signal(signal.SIGINT)
try:
    p.wait(timeout=5)
    print("SIGINT: child exited with", p.returncode)
except subprocess.TimeoutExpired:
    print("SIGINT: child still running 5 s after SIGINT (walk runs detached, not interruptible)")
    p.kill()
    p.wait()

res_read = run(30, "read", 60)
print("read of 30 Newton steps:", res_read)
assert res_read is not None

res_set = run(30, "setitem", 30)
print("t[...] = <30 Newton steps>:", res_set or "did not finish in 30 s")
res_sh = run(30, "shares", 30)
print("jix.shares_storage(<30 Newton steps>, t):", res_sh or "did not finish in 30 s")
assert res_set is not None, "t[...] = x did not finish in 30 s, while reading x takes milliseconds"
assert res_sh is not None, "jix.shares_storage(x, t) did not finish in 30 s, while reading x takes milliseconds"
