"""K281 (run 2026-12-25-scan-135-4): an archive whose dtype is an empty struct (itemsize 0)
passes the archive checks and is rejected only by tune, as UnsupportedDtype -> Python TypeError,
not as InvalidArchive -> RuntimeError like every other corrupt header.

Asserts the CORRECT behavior (RuntimeError), so it fails while the bug exists.
"""

import io
import struct

import numpy as np

import jix


def uleb(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def read_uleb(buf, pos):
    n = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        n |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return n, pos


def fields(msg):
    """Split a protobuf message into (tag, raw field bytes)."""
    pos = 0
    while pos < len(msg):
        start = pos
        key, pos = read_uleb(msg, pos)
        wire = key & 7
        if wire == 0:
            _, pos = read_uleb(msg, pos)
        elif wire == 2:
            n, pos = read_uleb(msg, pos)
            pos += n
        else:
            raise AssertionError(f"unexpected wire type {wire}")
        yield key >> 3, msg[start:pos]


buf = io.BytesIO()
jix.write_array(np.array([0, 1, 2, 3], dtype=np.uint8), buf)
data = buf.getvalue()
assert data[:4] == b"jix1"
pos = 4
msgs = []
for _ in range(3):
    n, pos = read_uleb(data, pos)
    msgs.append(data[pos : pos + n])
    pos += n

# Dtype { struct: DtypeStruct {} (tag 2, empty), alignment: 1 (tag 5) }, itemsize 0 omitted
empty_struct = bytes([0x12, 0x00, 0x28, 0x01])
table = b"".join(raw if tag != 1 else b"\x0a" + uleb(len(empty_struct)) + empty_struct for tag, raw in fields(msgs[2]))

out = bytearray(b"jix1")
for m in (msgs[0], msgs[1], table):
    out += uleb(len(m)) + m
delta = len(out) - pos
for i in range(2):
    offset, size = struct.unpack_from("<qQ", data, pos + 16 * i)
    out += struct.pack("<qQ", offset + delta, size)
out += data[pos + 32 :]

try:
    jix.read_array(io.BytesIO(bytes(out)))
except RuntimeError as e:
    print("OK: RuntimeError:", e)
except TypeError as e:
    print("BUG: TypeError (UnsupportedDtype) instead of RuntimeError (InvalidArchive):", e)
    raise SystemExit(1)
else:
    print("BUG: the archive was accepted")
    raise SystemExit(1)
