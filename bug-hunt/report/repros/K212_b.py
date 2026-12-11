# K212: a pickle round trip of a compact array is not transparent for its read size.
# pickle.rs omits read_size when it equals ReadParams::default(), but unpickling reads the archive
# with read_params None, so CompactParams::tune floors the read size at one block. For an array
# whose block is larger than the default read-size min, built by jix.compact(numpy, ...) (which
# inherits the plain source's unraised default), the unpickled array gets a different read size,
# and f32 sums of lazy views over it change. copy.copy / copy.deepcopy keep it.
# Asserts the CORRECT behavior (the round trip is transparent), so it fails while the bug exists.
import copy
import pickle

import numpy as np

import jix

SL = (slice(None), slice(0, 8))


def params_of(t):
    return t.__reduce__()[1][2][1]


# 1 MiB f32 blocks: larger than the default read-size min on common hosts (128K here)
a = (np.random.default_rng(1).standard_normal((65536, 64)) * 1000).astype(np.float32)
x = jix.compact(a, params={"block_shape": [4096, 64]})
y = pickle.loads(pickle.dumps(x))
print("x       :", params_of(x))
print("pickle  :", params_of(y))
print("copy    :", params_of(copy.copy(x)))
print("deepcopy:", params_of(copy.deepcopy(x)))

diffs = []
for seed in range(1, 8):
    b = (np.random.default_rng(seed).standard_normal((65536, 64)) * 1000).astype(np.float32)
    xb = jix.compact(b, params={"block_shape": [4096, 64]})
    yb = pickle.loads(pickle.dumps(xb))
    sx, sy = float(xb.slice(SL).sum().numpy()), float(yb.slice(SL).sum().numpy())
    print(f"seed {seed}: x.slice(..).sum() = {sx!r}, after pickle = {sy!r}")
    if sx != sy:
        diffs.append(seed)

ok = True
if params_of(x) != params_of(y):
    print(f"FAIL: pickle changed the params: {params_of(x)} -> {params_of(y)}")
    ok = False
if diffs:
    print(f"FAIL: pickle changed the f32 sum of a slice for seeds {diffs}")
    ok = False
assert ok, "pickle round trip is not transparent"
