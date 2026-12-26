"""Repro for K270 (run 2026-12-25-scan-135-1).

copy.copy / copy.deepcopy of a memory-mapped compact array KILL THE CHILD PROCESS (SIGABRT, exit -6)
while the bug exists, so every step runs in a subprocess; this script exits 1 if any child crashed.

The archive is an ordinary jix file (np.zeros(N, uint8) compacted with block_shape [1]: about 10
bytes of zstd data and 12 bytes of block location per block), read with mmap=True and the default
strict validation. Each child limits its address space (RLIMIT_AS) to its current size plus the data
section plus half the location table: enough for the copy of the data, not for the copy of the
table. BlockTable::to_owned (jix/src/storage/compact/construct.rs:88-98) reserves the data with
try_reserve_exact (fallible) and then the table with Vec::with_capacity (infallible), so the copy
aborts instead of raising. write_array of the same array to a file allocates the same table with
BlockLocation::alloc_table (try_reserve_exact) and works under the same limit (it needs no copy
of the data in memory); under a limit below the table size it raises instead.

Correct behavior: every step exits 0 (the copy either succeeds or raises).
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

import jix

N = 1 << 22  # 4.2M blocks: ~42 MB data section, 50 MB location table

CHILD = r"""
import copy, pickle, resource, sys
import jix
path, what, data_len, table_len, out = sys.argv[1:]
data_len, table_len = int(data_len), int(table_len)
a = jix.read_array(path, mmap=True)  # default validation: strict
vm = int([l for l in open("/proc/self/status") if l.startswith("VmSize")][0].split()[1]) * 1024
if what.endswith("_table_only"):
    limit = vm + table_len // 2  # the table alone does not fit
else:
    limit = vm + data_len + table_len // 2  # the data fits, data + table does not
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
try:
    if what.startswith("copy"):
        copy.copy(a)
    elif what.startswith("deepcopy"):
        copy.deepcopy(a)
    elif what.startswith("pickle"):
        pickle.dumps(a)
    elif what.startswith("write_array"):
        jix.write_array(a, out)
    print("ok")
except Exception as e:
    print("raised", type(e).__name__, str(e)[:100])
"""


def main():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "a.jix")
    data = np.zeros(N, np.uint8)
    jix.write_array(jix.compact(data, params={"block_shape": [1]}), path)
    file_len = os.path.getsize(path)
    table_len = 12 * N
    data_len = file_len - table_len
    a = jix.read_array(path, mmap=True)
    assert a.shape == (N,) and np.array_equal(a.numpy(), data)
    del a
    print(f"file {file_len} bytes, {N} blocks, data ~{data_len} bytes, location table {table_len} bytes")
    print("strict mmap read OK, values correct")

    crashed = False
    steps = ["write_array", "copy", "deepcopy", "pickle_table_only", "copy_table_only"]
    for i, what in enumerate(steps):
        out = os.path.join(d, f"out{i}.jix")
        r = subprocess.run(
            [sys.executable, "-I", "-c", CHILD, path, what, str(data_len), str(table_len), out],
            capture_output=True,
            text=True,
            check=False,
        )
        msg = r.stdout.strip() or r.stderr.strip().splitlines()[0] if (r.stdout or r.stderr) else ""
        print(f"[{what}] exit {r.returncode}: {msg}")
        if r.returncode != 0:
            crashed = True
        if os.path.exists(out):
            os.remove(out)
    os.remove(path)
    os.rmdir(d)
    if crashed:
        print("FAIL: a copy killed the process instead of raising")
        sys.exit(1)
    print("PASS")


main()
