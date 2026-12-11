"""K232: a NumPy struct dtype with a zero-sized field at the same offset as a non-zero-sized one
converts only when the zero-sized field is listed first. Asserts the correct behavior: the
assertions fail while the bug exists."""

import numpy as np

import jix

empty = np.dtype([])
cases = {
    "zst_first": np.dtype({"names": ["z", "a"], "formats": [empty, "<i4"], "offsets": [0, 0], "itemsize": 4}),
    "zst_second": np.dtype({"names": ["a", "z"], "formats": ["<i4", empty], "offsets": [0, 0], "itemsize": 4}),
    "mid_layout_order": np.dtype(
        {"names": ["a", "z", "b"], "formats": ["<i4", empty, "<i4"], "offsets": [0, 4, 4], "itemsize": 8}
    ),
    "mid_listed_last": np.dtype(
        {"names": ["a", "b", "z"], "formats": ["<i4", "<i4", empty], "offsets": [0, 4, 4], "itemsize": 8}
    ),
    # The fields-dict form: NumPy itself orders the names by offset.
    "fields_dict": np.dtype({"a": ("<i4", 0), "z": (empty, 0)}),
}
failures = []
for name, dt in cases.items():
    x = np.arange(3 * dt.itemsize, dtype=np.uint8).view(dt)
    print(f"{name}: numpy names {dt.names}, offsets {[dt.fields[n][1] for n in dt.names]}")
    try:
        y = jix.asarray(x).numpy()
        ok = y.tobytes() == x.tobytes()
        print(f"  ok: bytes equal {ok}; jix dtype names {y.dtype.names}")
    except Exception as e:  # noqa: BLE001
        print(f"  {type(e).__name__}: {e}")
        failures.append(name)

assert not failures, f"rejected valid layouts: {failures}"
