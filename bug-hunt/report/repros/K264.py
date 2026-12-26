"""K264 (K190 follow-up): jix.write_array's docstring leaves `split_byte_planes` out of the group
of codec keys that reset each other.

The docstring (jix-py/src/archive.rs:227-229) says: "Unset keys are inherited from the source
array, except that setting any of `codec`, `compression_level` or `filters` resets the other two to
their defaults." In core, `split_byte_planes` belongs to the same group
(jix/src/storage/params.rs:307-338, CompactParams::split_byte_planes seeds CodecParams::default, and
inherit_unset_from_spec inherits codec_params only when wholly unset, params.rs:357-359).

The repro checks the behavior against the docstring and passes once either is fixed:
- if write_array inherits `split_byte_planes` / `compression_level` per key, the doc holds;
- otherwise the docstring must name `split_byte_planes` among the keys that reset each other.
It fails today.
"""

import io
import re

import numpy as np

import jix


def archive(a, params=None):
    buf = io.BytesIO()
    jix.write_array(a, buf, params=params)
    return buf.getvalue()


rng = np.random.default_rng(0)
y = rng.integers(0, 4, 1 << 16).astype(np.int32).cumsum().astype(np.int32)

# Case A: source has level 19 + split_byte_planes=True; write a lazy view with only level=19.
src = jix.compact(y, params={"compression_level": 19, "split_byte_planes": True})
v = src + 0
got_a = archive(v, {"compression_level": 19})
inherit_a = archive(v, {"compression_level": 19, "split_byte_planes": True})
reset_a = archive(v, {"compression_level": 19, "split_byte_planes": False})
assert inherit_a != reset_a, "the two settings must give different bytes for the check to mean anything"
print("A: level only -> split inherited:", got_a == inherit_a, "| split reset to False:", got_a == reset_a)

# Case B: source has level 19 (split off); write a lazy view with only split_byte_planes=True.
src2 = jix.compact(y, params={"compression_level": 19})
v2 = src2 + 0
got_b = archive(v2, {"split_byte_planes": True})
inherit_b = archive(v2, {"split_byte_planes": True, "compression_level": 19})
reset_b = archive(v2, {"split_byte_planes": True, "compression_level": 3})
assert inherit_b != reset_b
print("B: split only -> level 19 inherited:", got_b == inherit_b, "| level reset to 3:", got_b == reset_b)

doc = " ".join((jix.write_array.__doc__ or "").split())
m = re.search(r"Unset keys are inherited from the source array(.*?)\.", doc)
sentence = m.group(0) if m else ""
print("docstring sentence:", repr(sentence))

behavior_inherits = got_a == inherit_a and got_b == inherit_b
doc_names_split_in_group = "except" in sentence and "split_byte_planes" in sentence
print(
    "behavior inherits per key:",
    behavior_inherits,
    "| doc names split_byte_planes in reset group:",
    doc_names_split_in_group,
)

assert behavior_inherits or doc_names_split_in_group, (
    "write_array docstring promises split_byte_planes / compression_level are inherited when unset, "
    "but setting the other resets them to their defaults"
)
print("OK")
