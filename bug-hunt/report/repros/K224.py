"""K224 repro: `a[i] = <Python int in [2**63, 2**64)>` on a uint64 mutable array.

Asserts the CORRECT behavior (the value fits uint64, so the write succeeds, as it does for
np.uint64(2**63), np.asarray(2**63), [2**63], jix.compact([2**63], dtype=np.uint64) and numpy's
own `n[0] = 2**63`), so it fails while the bug exists.
Run: .venv/bin/python bug-hunt/report/repros/K224.py
"""

import numpy as np

import jix


def new_mutable(kind, data):
    if kind == "compact":
        return jix.compact(data, mutable=True)
    return jix.asarray(data).plain(mutable=True)


failures = []
for kind in ["compact", "plain"]:
    # Equivalent spellings of the same in-range value all work:
    for v in [np.uint64(2**63), np.asarray(2**63)]:
        a = new_mutable(kind, np.zeros(2, dtype=np.uint64))
        a[0] = v
        assert a.numpy().tolist() == [2**63, 0], (kind, v)
    a = new_mutable(kind, np.zeros(2, dtype=np.uint64))
    a[0:1] = [2**63]
    assert a.numpy().tolist() == [2**63, 0], kind
    # Out-of-range ints keep raising (pinned by test_setitem_python_int_out_of_range_raises):
    for v in [-1, 2**64]:
        try:
            a[0] = v
            failures.append(f"{kind}: a[0] = {v} did not raise")
        except OverflowError:
            pass

    # The bug: a plain Python int with the same value is rejected.
    for v in [2**63, 2**64 - 1]:
        a = new_mutable(kind, np.zeros(2, dtype=np.uint64))
        try:
            a[0] = v
            got = a.numpy().tolist()
            if got != [v, 0]:
                failures.append(f"{kind}: a[0] = {v} wrote {got}")
        except Exception as e:  # noqa: BLE001
            failures.append(f"{kind}: a[0] = {v} raised {type(e).__name__}: {e}")

n = np.zeros(2, dtype=np.uint64)
n[0] = 2**63
assert n.tolist() == [2**63, 0]
assert jix.compact([2**63], dtype=np.uint64).numpy().tolist() == [2**63]
assert jix.asarray(2**63, dtype=np.uint64).numpy().tolist() == 2**63

for f in failures:
    print("FAIL", f)
assert not failures, f"{len(failures)} failures"
print("OK")
