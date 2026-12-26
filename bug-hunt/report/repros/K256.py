# Repro for K256 (run 2026-12-25-fixcheck-2): an 8-dim view of a 7-dim array compacted with
# [byte-shuffle, bit-shuffle] inherits that filter chain (shape ops reset only delta / dim-permute
# filters), which is invalid on 8 dims, so compact / write_array of the valid view fail.
# (pickle refuses lazy views by design, so it is not part of this.)
# Asserts the correct behavior: exits non-zero while the bug exists.
import io
import sys

import numpy as np

import jix

x = np.arange(2 * 2 * 2 * 2 * 2 * 2 * 3, dtype=np.uint16).reshape(2, 2, 2, 2, 2, 2, 3)
a = jix.compact(x, params={"filters": ["byte-shuffle", "bit-shuffle"]})
v = a.reshape((1, 2, 2, 2, 2, 2, 2, 3))
assert v.ndim == 8 and np.array_equal(v.numpy(), x[None]), "the view itself reads fine"

failed = []
for name, fn in [
    ("jix.compact(v)", lambda: jix.compact(v)),
    ("jix.write_array(v, buf)", lambda: jix.write_array(v, io.BytesIO())),
]:
    try:
        r = fn()
        if r is not None:
            assert np.array_equal(r.numpy(), x[None])
        print(name, "OK")
    except Exception as e:  # noqa: BLE001
        print(name, "->", type(e).__name__, e)
        failed.append(name)

sys.exit(1 if failed else 0)
