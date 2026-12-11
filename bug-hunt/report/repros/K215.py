"""K215: `a[...] = value` with a jix array value goes through `assign_array(.., None)`
(jix-py/src/array.rs:1004), which takes the read params of the VALUE, not of the target `a`
(jix/src/array/write.rs:197-206). The Compact write sizes its chunk buffer by that read size
(jix/src/storage/compact.rs:959-977), so the target's own `read_size` is ignored.

Measured as the growth of the peak RSS during the write, in a fresh subprocess per case (the
peak is reset with /proc/self/clear_refs after the setup). Asserts the documented behavior: the
write's buffers follow the target's read size, whatever the value carries.
"""

import subprocess
import sys

CHILD = r"""
import sys
import numpy as np
import jix

def vm_hwm_kib():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])

n = 1 << 24  # 64 MiB of int32, blocks of 4 KiB
value_read_size = int(sys.argv[1])
a = jix.compact(np.zeros(n, "i4"), params={"block_shape": [1024], "read_size": (4096, 4096)}, mutable=True)
v = jix.compact(np.arange(n, dtype="i4"), params={"block_shape": [1024], "read_size": (value_read_size, value_read_size)})
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
before = vm_hwm_kib()
a[:] = v
after = vm_hwm_kib()
assert (np.asarray(a[: 1 << 10]) == np.arange(1 << 10, dtype="i4")).all()
print(after - before)
"""


def growth_kib(value_read_size):
    out = subprocess.run(
        [sys.executable, "-c", CHILD, str(value_read_size)], capture_output=True, text=True, check=False
    )
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    return int(out.stdout.strip())


small = growth_kib(4096)
large = growth_kib(1 << 28)
print(
    f"peak RSS growth of a[:] = v (target read_size 4096): value read_size 4096: {small} KiB, value read_size 2**28: {large} KiB"
)
assert large <= small + 4096, (
    f"the target's read_size is ignored: the write grew the peak RSS by {large} KiB vs {small} KiB"
)
