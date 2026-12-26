# Verifier repro for K275 (run 2026-12-25-scan-135-3): a crafted archive whose TOC places its
# (empty) sections at offset 0, before the TOC, leaves a file-like reader back at the archive start
# after a successful jix.read_array, so a read-until-EOF loop re-reads the same archive forever.
#
# Asserts the CORRECT behavior (the loop ends, by reaching EOF or by a read raising), so it fails
# with an AssertionError while the bug exists.
import io

import numpy as np

import jix


def toc_offset(data):
    pos = 4  # magic
    for _ in range(3):  # three uleb128-length-prefixed protobuf messages
        n = shift = 0
        while True:
            c = data[pos]
            pos += 1
            n |= (c & 0x7F) << shift
            shift += 7
            if c < 0x80:
                break
        pos += n
    return pos


buf = io.BytesIO()
jix.write_array(jix.compact(np.zeros(0, dtype=np.uint8)), buf)
one = bytearray(buf.getvalue())
toc = toc_offset(one)
assert toc + 32 == len(one)
one[toc : toc + 32] = bytes(32)  # both (empty) sections at offset 0

stream = io.BytesIO(bytes(one) * 2)
end = len(one) * 2
reads = 0
while stream.tell() < end:
    try:
        a = jix.read_array(stream)  # default validation (strict)
    except Exception as e:  # noqa: BLE001 - a fix may reject the archive instead
        print("read", reads, "raised", type(e).__name__, e)
        break
    reads += 1
    print("read", reads, "shape", a.shape, "tell after", stream.tell())
    assert reads <= 2, f"the loop does not advance: {reads} successful reads of 2 archives, tell() = {stream.tell()}"
print("OK: the loop ended after", reads, "reads")
