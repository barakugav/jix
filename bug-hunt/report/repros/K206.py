"""K206 repro (Python): copy.copy / pickle.dumps / write_array of a small Strict-valid archive whose
block locations all cover the whole data section.

The crafted archive reads correctly (every block = the zstd frame of one 0 byte followed by a zstd
skippable frame covering the rest of the data section), but BlockTable::to_owned and the archive
writer copy every block's bytes separately, so copy.copy asks for nblocks * data_len bytes.

The crashing steps run in a subprocess with RLIMIT_AS = 8 GiB, so the outcome does not depend on
the host's overcommit settings. CORRECT behavior: each step either succeeds with bounded memory or
raises a Python exception. The script exits non-zero while the bug exists (child killed by SIGABRT).
"""

import io
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

import jix

STEPS = ["copy", "deepcopy", "pickle"]


def craft(n: int) -> bytes:
    a = jix.compact(np.zeros(n, np.uint8), params={"block_shape": [1]})
    buf = io.BytesIO()
    jix.write_array(a, buf)
    b = bytearray(buf.getvalue())
    magic = b"\x28\xb5\x2f\xfd"
    for p in range(len(b) - 12 * n):
        off0, f = struct.unpack_from("<QI", b, p)
        if off0 != 0 or not 0 < f <= 64:
            continue
        if b[p + 12 * n : p + 12 * n + 4] != magic:
            continue
        if all(struct.unpack_from("<QI", b, p + 12 * i) == (i * f, f) for i in range(n)):
            break
    else:
        raise RuntimeError("location table not found")
    data_start, data_len = p + 12 * n, n * f
    struct.pack_into("<II", b, data_start + f, 0x184D2A50, data_len - f - 8)  # skippable frame
    for i in range(n):
        struct.pack_into("<QI", b, p + 12 * i, 0, data_len)
    return bytes(b)


def child(path: str, step: str) -> None:
    import copy
    import pickle
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
    a = jix.read_array(path)  # default validation = strict
    print(f"[{step}] read_array (strict) OK; all zero: {bool((a.numpy() == 0).all())}", flush=True)
    try:
        if step == "copy":
            copy.copy(a)
        elif step == "deepcopy":
            copy.deepcopy(a)
        elif step == "pickle":
            pickle.dumps(a)
        print(f"[{step}] OK", flush=True)
    except Exception as e:  # noqa: BLE001 - a clean exception is the correct outcome too
        print(f"[{step}] raised {type(e).__name__}: {e}", flush=True)


def main() -> int:
    if len(sys.argv) == 3:
        child(sys.argv[1], sys.argv[2])
        return 0
    n = 200_000
    data = craft(n)
    failed = False
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "f006.jix")
        with open(path, "wb") as fh:
            fh.write(data)
        print(f"file {len(data)} bytes, {n} blocks")
        for step in STEPS:
            env = dict(os.environ, RUST_BACKTRACE="0")
            r = subprocess.run(
                [sys.executable, __file__, path, step], capture_output=True, text=True, env=env, check=False
            )
            out = (r.stdout + r.stderr).strip()
            print(out)
            print(f"[{step}] child exit status {r.returncode}")
            if r.returncode != 0:
                failed = True
    if failed:
        print("FAIL: a step crashed the interpreter instead of returning or raising")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
