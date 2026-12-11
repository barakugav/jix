# K205: a mutable array read with validation="minimal" from an archive whose last block location
# is out of the data bounds. `m[0] = v` (block 0, valid) raises once the write garbage passes half
# the used bytes, although the write was applied; every later write raises too.
# Correct behavior asserted: a write that raises leaves the array unchanged. Fails while the bug
# exists.
import io
import struct

import numpy as np

import jix

a = jix.compact(np.arange(64, dtype=np.int32) * 7 + 3, params={"block_shape": [8]})
buf = io.BytesIO()
jix.write_array(a, buf)
data = bytearray(buf.getvalue())


def find_table(b, n):
    for p in range(len(b) - 12 * n):
        exp = 0
        ok = True
        for i in range(n):
            off, ln = struct.unpack_from("<QI", b, p + 12 * i)
            if off != exp or ln == 0 or ln > 10000:
                ok = False
                break
            exp += ln
        if ok:
            return p
    raise AssertionError("table not found")


p = find_table(data, 8)
struct.pack_into("<Q", data, p + 12 * 7, 1 << 40)  # block 7 -> out of bounds
m = jix.read_array(io.BytesIO(bytes(data)), validation="minimal", mutable=True)

bad = []
for k in range(1, 8):
    before = np.asarray(m[0:8]).copy()
    try:
        m[0] = 1000 + k
        err = None
    except Exception as e:  # noqa: BLE001
        err = e
    after = np.asarray(m[0:8]).copy()
    print(f"write {k}: {err!r}, element 0: {before[0]} -> {after[0]}")
    if err is not None and not np.array_equal(before, after):
        bad.append(k)
assert not bad, f"writes {bad} raised but were applied"
print("OK")
