"""K233 repro: jix-py dtype_from_numpy (jix-py/src/dtype.rs:201-214) expands a NumPy struct dtype
that reuses one sub-dtype object (a DAG) into a tree of owned jix Dtypes, one node per leaf path.
With zero-sized struct fields nothing caps the number of paths (the 32-level nesting cap still
allows 2^31), so a NumPy dtype of a few dozen field entries makes jix.asarray of a 4-byte array
spend time and memory exponential in the dtype's size.

Asserts the CORRECT behavior, so it fails while the bug exists: converting the dtype costs time and
memory roughly linear in the size of the NumPy dtype (here 2k field entries for depth k), or the
conversion is refused with a clean ValueError. Each measurement runs in a fresh subprocess so the
max-RSS delta belongs to that one conversion.

Run: .venv/bin/python bug-hunt/report/repros/K233.py
"""

import json
import resource
import subprocess
import sys
import time


def dag_dtype(depth):
    import numpy as np

    d = np.dtype([])  # zero-sized struct
    for _ in range(depth):
        # Both fields are the SAME numpy dtype object: building this is O(depth).
        d = np.dtype({"names": ["a", "b"], "formats": [d, d], "offsets": [0, 0], "itemsize": 0})
    # A 1-byte outer struct, so the array is not zero-sized (zero-sized arrays are rejected).
    return np.dtype({"names": ["x", "z"], "formats": ["u1", d], "offsets": [0, 1], "itemsize": 1})


def child(depth):
    import numpy as np

    import jix

    x = np.zeros(4, dtype=dag_dtype(depth))  # a 4-byte array
    r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    try:
        a = jix.asarray(x)
        outcome = "ok"
    except ValueError as e:
        a = None
        outcome = f"ValueError: {e}"
    t1 = time.perf_counter()
    r1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t_numpy = None
    if a is not None:
        t2 = time.perf_counter()
        y = a.numpy()
        t_numpy = time.perf_counter() - t2
        assert y.tobytes() == x.tobytes()
    print(
        json.dumps(
            {
                "depth": depth,
                "outcome": outcome,
                "asarray_s": t1 - t0,
                "rss_delta_mib": (r1 - r0) / 1024,
                "numpy_s": t_numpy,
            }
        )
    )


def measure(depth):
    p = subprocess.run(
        [sys.executable, __file__, "child", str(depth)], capture_output=True, text=True, timeout=600, check=False
    )
    assert p.returncode == 0, f"child depth={depth} exited {p.returncode}: {p.stderr[-2000:]}"
    r = json.loads(p.stdout.strip().splitlines()[-1])
    print(
        f"depth={depth:2d} ({2 * depth + 2} numpy field entries, 2^{depth} leaf paths): "
        f"jix.asarray {r['asarray_s']:.3f} s, max RSS +{r['rss_delta_mib']:.0f} MiB, "
        f"numpy() {r['numpy_s'] if r['numpy_s'] is None else round(r['numpy_s'], 3)} s -> {r['outcome']}",
        flush=True,
    )
    return r


def main():
    small = measure(14)
    large = measure(20)
    if large["outcome"] != "ok":
        # A clean refusal (e.g. a cap on the total field count) is acceptable.
        print("PASS: the DAG dtype is refused cleanly")
        return
    # 2*20+2 vs 2*14+2 field entries: linear cost would grow ~1.4x. Allow a generous 10x.
    ratio = large["asarray_s"] / max(small["asarray_s"], 1e-3)
    print(f"time ratio depth 20 / depth 14: {ratio:.1f}x (field entries grew 1.4x, leaf paths 64x)")
    assert ratio < 10, f"jix.asarray time grows with the leaf paths, not the dtype size: {ratio:.1f}x"
    assert large["rss_delta_mib"] < 64, (
        f"jix.asarray of a 4-byte array with a {2 * 20 + 2}-entry dtype used +{large['rss_delta_mib']:.0f} MiB"
    )
    print("PASS")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "child":
        child(int(sys.argv[2]))
    else:
        main()
