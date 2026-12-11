"""K219: a numpy struct dtype whose fields are not in offset order comes back from jix with the
fields re-sorted by offset (jix-py/src/dtype.rs:215), so the dtype is not "preserved" as the
asarray / compact docs promise, and converting back to the source dtype with
np.asarray(a, dtype=src.dtype) (Array.__array__ -> astype, a by-POSITION struct cast in NumPy)
silently swaps the field values.

Asserts the CORRECT behavior: exits 1 while the bug exists.
Run: .venv/bin/python bug-hunt/report/repros/K219.py
"""

import sys

import numpy as np

import jix

x = np.zeros(3, np.dtype([("a", "<i4"), ("b", "<f4")]))
x["a"], x["b"] = [1, 2, 3], [0.5, 1.5, 2.5]
v = x[["b", "a"]]  # NumPy's field-reorder idiom: names ['b', 'a'], offsets [4, 0], itemsize 8
print("numpy", np.__version__)
print("source dtype:", v.dtype)

# NumPy control: the same round trip on a NumPy copy keeps every value.
np_rt = np.asarray(v.copy(), dtype=v.dtype)
assert np_rt["a"].tolist() == [1, 2, 3] and np_rt["b"].tolist() == [0.5, 1.5, 2.5]

fails = []
for name, make in [
    ("jix.asarray(v)", lambda: jix.asarray(v)),
    ("jix.compact(v)", lambda: jix.compact(v)),
    ("jix.compact(v).plain()", lambda: jix.compact(v).plain()),
]:
    arr = make()
    print(f"{name}: dtype = {arr.dtype}")
    # Documented: "When omitted, the input dtype is preserved."
    if arr.dtype != v.dtype:
        fails.append(f"{name}: dtype {arr.dtype} != source dtype {v.dtype}")
    # The round trip back to the source dtype must keep the values of every field.
    rt = np.asarray(arr, dtype=v.dtype)
    print(f"  np.asarray(arr, dtype=v.dtype): a = {rt['a'].tolist()}  b = {rt['b'].tolist()}")
    if rt["a"].tolist() != [1, 2, 3] or rt["b"].tolist() != [0.5, 1.5, 2.5]:
        fails.append(
            f"{name}: np.asarray(arr, dtype=v.dtype) gives a = {rt['a'].tolist()}, "
            f"b = {rt['b'].tolist()} (expected a = [1, 2, 3], b = [0.5, 1.5, 2.5])"
        )
    rt2 = np.array(arr, dtype=v.dtype)
    if rt2["a"].tolist() != [1, 2, 3]:
        fails.append(f"{name}: np.array(arr, dtype=v.dtype) gives a = {rt2['a'].tolist()}")
    if arr.numpy().tolist() != v.tolist():
        fails.append(f"{name}: numpy().tolist() {arr.numpy().tolist()} != source {v.tolist()}")

# jix control: an explicit dtype=v.dtype caches the source descr (ops/as_array.rs:74-77) and
# round-trips correctly, so the two asarray paths disagree.
ctl = jix.asarray(v, dtype=v.dtype)
ctl_rt = np.asarray(ctl, dtype=v.dtype)
print("control jix.asarray(v, dtype=v.dtype):", ctl.dtype == v.dtype, ctl_rt.tolist())

print("FAILS", len(fails))
for f in fails:
    print("  " + f)
sys.exit(1 if fails else 0)
