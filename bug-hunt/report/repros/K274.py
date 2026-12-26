"""K274: filter options in `params` skip the TypeError wrapping every other params key gets.

An out-of-range delta `dim` or dim-permute `dims` entry raises a bare OverflowError whose message
names neither the filter nor the option, while an out-of-range top-level key (compression_level,
block_shape, ...) raises a TypeError naming the key. Asserts the consistent behavior (a TypeError
or ValueError naming the option), so it fails while the bug exists.

Run: .venv/bin/python bug-hunt/report/repros/K274.py
"""

import io

import numpy as np

import jix

x = np.zeros((8, 8), np.float32)

# Baseline: a top-level key with an out-of-range int names the key.
try:
    jix.compact(x, params={"compression_level": 2**40})
except TypeError as e:
    assert "compression_level" in str(e), e
    print(f"baseline compression_level 2**40 -> {type(e).__name__}: {e}")

cases = [
    ("delta dim 256", [("delta", {"dim": 256})], "dim"),
    ("delta dim -1", [("delta", {"dim": -1})], "dim"),
    ("dim-permute dims [-1, 0]", [("dim-permute", {"dims": [-1, 0]})], "dims"),
    ("dim-permute dims [2**70, 0]", [("dim-permute", {"dims": [2**70, 0]})], "dims"),
]

failures = []
for label, filters, option in cases:
    for fn_name, call in [
        ("compact", lambda f=filters: jix.compact(x, params={"filters": f})),
        ("write_array", lambda f=filters: jix.write_array(x, io.BytesIO(), params={"filters": f})),
    ]:
        try:
            call()
        except Exception as e:  # noqa: BLE001
            ok = isinstance(e, (TypeError, ValueError)) and option in str(e)
            print(f"{fn_name:12s} {label:30s} -> {type(e).__name__}: {e}  [{'ok' if ok else 'BUG'}]")
            if not ok:
                failures.append(f"{fn_name} {label}: {type(e).__name__}: {e}")
        else:
            failures.append(f"{fn_name} {label}: no error")

assert not failures, "filter option errors are not wrapped like other params:\n" + "\n".join(failures)
print("OK")
