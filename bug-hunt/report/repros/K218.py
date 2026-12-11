# Repro K218 (run 2026-12-10-scan-129-3): reading a 1-byte field of a compact array of 4097-byte
# records pulls (read_size / 1 B) * 4097 B from the parent per read pass, here the whole parent
# region, because the read is sized at the field (output) itemsize while SubDtype pulls the same
# region from its parent at the parent itemsize.
#
# Each case runs in a fresh subprocess and reports how much its max RSS grew during the read.
# Asserts the CORRECT behavior (the field read grows RSS by far less than the parent region), so
# it fails while the bug exists.
import subprocess
import sys

CHILD = r"""
import resource, sys
import numpy as np
import jix
n = int(sys.argv[1]); mode = sys.argv[2]
dt = np.dtype([("image", "u1", (64, 64)), ("label", "u1")])  # itemsize 4097
rec = np.zeros(1, dtype=dt); rec["label"] = 7
a = jix.compact(np.broadcast_to(rec, (n,)))
del rec
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if mode == "field":
    out = jix.dtype_sub_field(a, "label").numpy()
    assert out.shape == (n,) and (out == 7).all()
else:  # control: one whole record, read through the same compact array
    out = a.numpy(slice(0, 1))
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print((peak - base) / 1024, out.nbytes)
"""

MIB = 1 << 20
results = {}
for n, mode in [(16384, "control"), (16384, "field"), (65536, "field")]:
    r = subprocess.run([sys.executable, "-c", CHILD, str(n), mode], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        print(f"{mode} n={n}: exit {r.returncode}\n{r.stderr[-2000:]}")
        sys.exit(1)
    grew_mib, nbytes = r.stdout.split()
    grew_mib = float(grew_mib)
    results[(n, mode)] = grew_mib
    print(f"{mode}: n={n} parent region {n * 4097 / MIB:.1f} MiB, output {nbytes} B, maxrss grew {grew_mib:.1f} MiB")

failed = False
for (n, mode), grew_mib in results.items():
    if mode == "field" and grew_mib > 16:
        print(
            f"FAIL: reading {n} B of 1-byte labels grew RSS by {grew_mib:.1f} MiB "
            f"(parent region {n * 4097 / MIB:.1f} MiB; expected about one read size, ~1 MiB)"
        )
        failed = True
sys.exit(1 if failed else 0)
