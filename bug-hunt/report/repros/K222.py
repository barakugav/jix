"""K222 (run 2026-12-11-scan-129-4): file-likes whose seek()/tell() report positions >= 2**63 make
jix.read_array / jix.write_array panic (PanicException, debug extension) on unchecked position
arithmetic in jix/src/archive/common.rs:123 and jix/src/archive/block.rs:164, instead of raising an
ordinary exception like every other misbehaving file-like (jix-py/python/tests/test_bad_input.py).

Asserts the CORRECT behavior (an ordinary Exception, never a PanicException), so it fails while the
bug exists. Run: .venv/bin/python bug-hunt/report/repros/K222.py
"""

import io
import sys

import numpy as np

import jix


def serialized():
    buf = io.BytesIO()
    jix.write_array(jix.compact(np.arange(10)), buf)
    return buf.getvalue()


class HugeEnd(io.BytesIO):
    """A reader whose seek(0, 2) reports the end at 2**63 (and ignores absurd relative seeks)."""

    def seek(self, off, whence=0):
        r = super().seek(off, whence) if abs(off) < 2**62 else 0
        return 2**63 if whence == 2 else r


class HugeTell(io.BytesIO):
    """A writer whose tell() always reports 2**64 - 1 and whose seek() returns None."""

    def tell(self):
        return 2**64 - 1

    def seek(self, off, whence=0):
        super().seek(off, whence)


def outcome(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - an ordinary Python exception: the correct outcome
        return "ok", f"{type(e).__name__}: {str(e)[:80]}"
    except BaseException as e:  # noqa: BLE001 - PanicException derives from BaseException
        return "bug", f"{type(e).__name__}: {str(e)[:80]}"
    return "ok", "no exception"


failed = False
for name, fn in [
    ("reader end=2**63", lambda: jix.read_array(HugeEnd(serialized()))),
    ("writer tell=2**64-1", lambda: jix.write_array(jix.compact(np.arange(10)), HugeTell())),
]:
    status, msg = outcome(fn)
    print(f"{name}: {status}: {msg}")
    failed |= status == "bug"

if failed:
    print("FAIL: a file-like with a huge position raised PanicException instead of an ordinary exception")
    sys.exit(1)
print("PASS")
