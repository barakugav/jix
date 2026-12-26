# K249: jix/src/ops/sub_dtype.rs:124 `8 * read_size.nitems(inner_itemsize).1` overflows u64 for a
# 1-byte parent struct with a read size max >= 2**61 bytes. The debug extension raises
# pyo3_runtime.PanicException for every such max. A release build wraps: max = 2**62 (clamped to
# 2**62 - 1) reads correctly, but max = 2**61 makes the threshold 0 and SubDtype recurses into its
# own tiled read forever (stack overflow abort; shown with the Rust release repro). Each case runs
# in a subprocess so an abort is reported as an exit status. Asserts the correct result.
import subprocess
import sys

CHILD = """
import sys
import numpy as np
import jix

x = np.zeros(16, dtype=[("a", "u1")])
x["a"] = np.arange(16)
rs = int(sys.argv[1])
a = jix.compact(x, params={"read_size": (rs, rs)})
assert a.numpy()["a"].tolist() == list(range(16))  # the parent itself reads fine
try:
    got = jix.dtype_sub_field(a, "a").numpy()
except BaseException as e:  # noqa: BLE001 - PanicException derives from BaseException
    print("  raised", type(e).__name__, e)
    raise SystemExit(1)
assert got.tolist() == list(range(16)), got
print("  ok", got.tolist())
"""

failed = False
for rs in (2**62, 2**61, 2**61 - 1):
    print(f"read_size = ({rs}, {rs}):")
    r = subprocess.run([sys.executable, "-I", "-c", CHILD, str(rs)], capture_output=True, text=True, check=False)
    print(r.stdout.rstrip())
    if r.returncode != 0:
        print(f"  FAILED: exit status {r.returncode}")
        failed = True
sys.exit(1 if failed else 0)
