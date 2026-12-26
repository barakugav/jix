# Repro for K278 (run 2026-12-25-scan-135-3), a new trigger of K256: each extra non-last
# byte-shuffle adds a bytes dim, so a chain of k leading byte-shuffles is valid only on blocks of
# n dims with n + k - 1 < 8. Shape ops reset only delta / dim-permute filters, so a 6-dim view of a
# valid 5-dim array with 3 x byte-shuffle + bit-shuffle (and a 7-dim view of a 6-dim array with
# 2 x byte-shuffle + bit-shuffle) inherits an invalid chain: compact / write_array fail.
# K256 covers only 8-dim views (k = 1).
# Asserts the correct behavior: exits non-zero while the bug exists.
import io
import sys

import numpy as np

import jix

cases = []
# k = 3: 5-dim source, 6-dim view
x5 = np.arange(48, dtype=np.uint16).reshape(2, 2, 2, 2, 3)
a5 = jix.compact(x5, params={"filters": ["byte-shuffle"] * 3 + ["bit-shuffle"]})
assert np.array_equal(jix.compact(a5).numpy(), x5), "the 5-dim source compacts fine"
cases.append(("k=3 6-dim reshape view", a5.reshape((1, 2, 2, 2, 2, 3)), x5[None]))
# k = 2: 6-dim source, 7-dim view
x6 = np.arange(96, dtype=np.uint16).reshape(2, 2, 2, 2, 2, 3)
a6 = jix.compact(x6, params={"filters": ["byte-shuffle"] * 2 + ["bit-shuffle"]})
assert np.array_equal(jix.compact(a6).numpy(), x6), "the 6-dim source compacts fine"
cases.append(("k=2 7-dim reshape view", a6.reshape((2, 2, 1, 2, 2, 2, 3)), x6.reshape(2, 2, 1, 2, 2, 2, 3)))

failed = []
for label, v, expected in cases:
    assert np.array_equal(v.numpy(), expected), "the view itself reads fine"
    for name, fn in [
        ("jix.compact(v)", lambda v=v: jix.compact(v)),
        ("jix.write_array(v, buf)", lambda v=v: jix.write_array(v, io.BytesIO())),
    ]:
        try:
            r = fn()
            if r is not None:
                assert np.array_equal(r.numpy(), expected)
            print(label, name, "OK")
        except Exception as e:  # noqa: BLE001
            print(label, name, "->", type(e).__name__, e)
            failed.append((label, name))

sys.exit(1 if failed else 0)
