"""K252: jix.write_array accepts an archive whose block data crosses i64::MAX on a file-like,
and jix.read_array then rejects it ("stream position ... is larger than i64::MAX"). An archive
at offset 0 read with an explicit len is also rejected when the stream holds a byte past
i64::MAX. Asserts the CORRECT behavior (write and read agree), so it fails while the bug exists.
"""

import sys

import numpy as np

import jix

I64_MAX = 2**63 - 1


class Sparse:
    """Honest sparse file-like: any non-negative position, unwritten bytes read as 0."""

    def __init__(self, pos=0):
        self.pos = pos
        self.end = pos
        self.data = {}

    def write(self, b):
        b = bytes(b)
        for i, x in enumerate(b):
            self.data[self.pos + i] = x
        self.pos += len(b)
        self.end = max(self.end, self.pos)
        return len(b)

    def read(self, n=-1):
        avail = max(self.end - self.pos, 0)
        n = avail if n is None or n < 0 else min(n, avail)
        out = bytes(self.data.get(self.pos + i, 0) for i in range(n))
        self.pos += n
        return out

    def seek(self, off, whence=0):
        new = {0: off, 1: self.pos + off, 2: self.end + off}[whence]
        if new < 0:
            raise ValueError("negative seek")
        self.pos = new
        return new

    def tell(self):
        return self.pos

    def flush(self):
        pass


failures = []

a = jix.asarray((np.arange(4096, dtype=np.uint32) * 2654435761).astype(np.uint32))
probe = Sparse()
jix.write_array(a, probe)
total = probe.end
base = I64_MAX - total // 2
dev = Sparse(base)
try:
    jix.write_array(a, dev)
    w_ok = True
except Exception as e:  # noqa: BLE001
    w_ok = False
    print(f"write_array -> {type(e).__name__}: {e}")
print(f"archive of {total} bytes at base {base}: write_array ok={w_ok}, end {dev.end}")
dev.seek(base)
try:
    r = jix.read_array(dev, len=total)
    r_ok = np.array_equal(r.numpy(), a.numpy())
    print(f"read_array -> ok, equal={r_ok}")
except Exception as e:  # noqa: BLE001
    r_ok = False
    print(f"read_array -> {type(e).__name__}: {e}")
if w_ok != r_ok:
    failures.append("write_array accepted an archive that read_array rejects")

dev = Sparse()
small = jix.asarray(np.array([1, 2, 3, 4], np.int32))
jix.write_array(small, dev)
n = dev.end
dev.seek(2**63 + 100)
dev.write(b"\x01")
dev.seek(0)
try:
    r = jix.read_array(dev, len=n)
    print(f"archive at 0 (len {n}) of a stream ending at {dev.end}: ok {r.numpy()}")
except Exception as e:  # noqa: BLE001
    print(f"archive at 0 (len {n}) of a stream ending at {dev.end}: {type(e).__name__}: {e}")
    failures.append("archive at 0 with explicit len rejected because of a byte past i64::MAX")

if failures:
    print("FAIL:", "; ".join(failures))
    sys.exit(1)
print("OK")
