"""K272 (run 2026-12-25-scan-135-2): Array.to_plain aborts the interpreter on allocation failure.

`Array.plain()`, `copy.copy` / `copy.deepcopy` of a Plain-variant array and `_unpickle_array` of a
mutable Plain all go through core `Array::to_plain`, whose `PlainDataOwned::alloc` calls
`handle_alloc_error` (SIGABRT) when the allocator returns null. `numpy()` on the same array
allocates through NumPy and raises MemoryError. `copy.copy` of a Compact array of the same size
(`clone_compact`, fallible `try_reserve_exact`) is shown for comparison.

Each step runs in a child process (the abort kills it). Two settings:
  - "rlimit": RLIMIT_AS = 3 GiB and an 8 GiB dense copy (2^30 float64 from an 8-byte broadcast);
  - "nolimit": no limit, a 32 TiB dense copy (2^42 float64), which a heuristic-overcommit Linux
    host (vm.overcommit_memory=0) refuses at malloc, far below isize::MAX.

The script asserts the CORRECT behavior (each step raises a Python exception and the child exits
0), so it FAILS while the bug exists. Run: .venv/bin/python bug-hunt/report/repros/K272.py
"""

import subprocess
import sys
import textwrap

SETUPS = {
    "rlimit": textwrap.dedent("""
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
        N = 1 << 30
    """),
    "nolimit": "N = 1 << 42\n",
}

COMMON = textwrap.dedent("""
    import copy
    import numpy as np
    import jix
    big = np.broadcast_to(np.float64(1.0), (N,))  # 8 bytes of memory, N * 8 bytes logical
    p = jix.asarray(big)                         # zero-copy Plain variant with a 0 stride
""")

STEPS = {
    "p.numpy()  [reference]": "p.numpy()",
    "copy.copy(p)": "copy.copy(p)",
    "copy.deepcopy(p)": "copy.deepcopy(p)",
    "p.plain()": "p.plain()",
    "p.plain(mutable=True)": "p.plain(mutable=True)",
    "_unpickle_array mutable Plain": "jix._unpickle_array(1, 'Plain', (big, {'mutable': True}))",
    "(p + 1).plain()  [lazy view]": "(p + 1).plain()",
}

failures = []
for setup_name, setup in SETUPS.items():
    for name, code in STEPS.items():
        src = (
            setup
            + COMMON
            + textwrap.dedent(f"""
            try:
                {code}
                print("NO ERROR")
            except Exception as e:
                print("raised", type(e).__name__ + ":", str(e)[:90])
        """)
        )
        r = subprocess.run([sys.executable, "-I", "-c", src], capture_output=True, text=True, timeout=600, check=False)
        out = r.stdout.strip()
        lines = r.stderr.strip().splitlines()
        err = next((ln for ln in lines if "memory allocation" in ln), lines[-1] if lines else "")
        ok = r.returncode == 0 and out.startswith("raised")
        print(
            f"[{setup_name:7s}] {name:32s} exit={r.returncode:3d} {'OK  ' if ok else 'FAIL'} out={out!r} stderr={err!r}"
        )
        if not ok:
            failures.append((setup_name, name, r.returncode))

print()
if failures:
    print(f"{len(failures)} step(s) did not raise a Python exception (process killed or no error):")
    for f in failures:
        print("  ", f)
    sys.exit(1)
print("all steps raised a Python exception")
