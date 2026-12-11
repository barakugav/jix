"""K213: a pickle round trip of a compact array drops the spec's target block_size, and (when the
read size was the default) floors the read size at one block.

Asserts the CORRECT behavior (a pickle round trip keeps the same compaction / read params as the
original and as copy.copy), so it fails while the bug exists.

Run: .venv/bin/python bug-hunt/report/repros/K213.py
"""

import copy
import pickle

import numpy as np

import jix

failures = []


def stack_block_shape(x):
    return jix.compact(jix.stack([x] * 16)).block_shape


# (A) auto block shape (non-fixed dims, rescaled toward the spec's block_size) and (A2) an explicit
# user-set block_size: the unpickled array's block_size is the actual block bytes (12000), so a later
# compaction of a stack rescales the new dim to 1 instead of following the original target.
data = np.arange(1000 * 3, dtype=np.float32).reshape(1000, 3)
for label, params in [("A auto", {}), ("A2 block_size=1MiB", {"block_size": 1 << 20})]:
    a = jix.compact(data, params=params)
    b = pickle.loads(pickle.dumps(a))
    c = copy.copy(a)
    # The visible pickle params are equal, the hidden block_size is not
    assert a.__reduce__()[1][2][1] == b.__reduce__()[1][2][1] == {"block_shape_fixed_dims": [False, False]}
    ra, rb, rc = stack_block_shape(a), stack_block_shape(b), stack_block_shape(c)
    print(f"{label}: compact(stack 16) block shape: original {ra}, unpickled {rb}, copy.copy {rc}")
    if rb != ra or rb != rc:
        failures.append(f"{label}: unpickled compacts to {rb}, original {ra}, copy.copy {rc}")

# (B) default read size + a block larger than the default read-size minimum: the reader floors the
# read size at one block, and since the default read size is not pickled, the floored one sticks.
for bs in ([256, 256], [512, 512]):
    a = jix.compact(np.zeros((1024, 1024), np.float32), params={"block_shape": bs})
    b = pickle.loads(pickle.dumps(a))
    c = copy.copy(a)
    pa, pb, pc = (x.__reduce__()[1][2][1] for x in (a, b, c))
    print(f"B block_shape {bs}: params original {pa}, unpickled {pb}, copy.copy {pc}")
    if pb != pa or pb != pc:
        failures.append(f"B {bs}: params original {pa}, unpickled {pb}")

print("FAIL" if failures else "OK")
for f in failures:
    print("  " + f)
assert not failures
