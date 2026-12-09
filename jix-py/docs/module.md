
Multi-dimensional array library with block-compressed storage and lazy-evaluated operations.

The package provides Python bindings for the core `jix` library, which is implemented in Rust.
It is designed around two ideas:

**Block-based compression.** An array is split into a grid of fixed-size nd-blocks, each
compressed independently. On a read request for a sub-region of the array, only the blocks that
overlap the requested region are decompressed, so random access into large arrays is relatively
cheap. Similarly, mutating an element or a sub-region recompresses only the relevant blocks.

**Lazy operation chains.** Every operation - arithmetic, shape change, reduction, type cast -
returns a new view that wraps the input(s) and records the transformation; nothing is computed
until data is explicitly requested. A chain of such operations builds a pipeline that runs in a
single decompression pass the moment you ask for output (read an element or a sub-region).

The library is NumPy-compatible: arrays expose a NumPy `dtype`, accept NumPy index syntax,
and materialize to NumPy arrays on demand.


# Quick start

```python
import jix
import numpy as np

# Compress a NumPy array into block-compressed storage.
a = jix.compact(np.arange(1_000_000, dtype=np.float32).reshape(1000, 1000))

# Read single elements and a sub-region. Only the blocks they touch are
# decompressed, not the whole array, so random access reads are relatively fast.
assert a[0, 0] == 0
assert a[999, 999] == 999_999
assert a[0, 0:10].tolist() == list(range(10))

# Build a lazy pipeline - no decompression happens yet.
result = (a - a.mean(dim=0)) / a.std(dim=1)

# Materialize the pipeline into a NumPy array.
out = result.numpy()

# Or write straight to disk - blocks are decompressed, transformed,
# and re-compressed one at a time without materializing the full result,
# not even in its compressed form.
result.write_to("normalized.jix")

# Load back; use mmap=True for zero-copy access to large files.
b = jix.read_array("normalized.jix", mmap=True)
print(b.shape, b.dtype)  # (1000, 1000) float32
```

# When should I use this library?

Jix's two main features - block-compressed ndarrays and lazy operation chains -
can be used independently, and each fits a different scenario.

- **Random access to a compressed array.**
    When you want to minimize the size of an array - on disk or in memory - but still need
    to read small regions of it at a time, jix's compact arrays let you decompress just the
    blocks that overlap each read. The same applies when you have many small arrays and want
    to keep their combined footprint low.
    A classic example is a machine-learning data loader that randomly samples chunks from
    a large dataset. This use case needs only the compact array - no lazy pipeline required.
- **Reducing peak memory usage of array ops**
    Usually, in crates like `ndarray` or the `NumPy` library, a full intermediate array is
    allocated for every step in a chain of operations, which can lead to high peak memory usage.
    Jix's lazy operation chains avoid this by building a pipeline that compute each output block
    one by one, so the peak memory is bounded by O(block_size). This also has the benefit of
    better cache locality, but most of the times this alone doesn't achieve better performance
    than the common eager libraries.
- **Computation on arrays that don't fit in memory.**
    For arrays too large to hold in memory, jix's lazy operation chains let you mmap an array
    from disk, apply a pipeline of operations on top of it, and stream the result back to
    disk - without ever holding the full array in memory, not even in its compressed form.
    This use case needs only the lazy pipeline; you can build it on a plain array backed
    by an mmap'd file, without using the compact format.

## When NOT to use jix

- if you want to compress an array but always read it in full, you don't need jix at all - just
    zip and unzip the whole array with a general-purpose compressor. Although some of jix filters
    are dtype aware, so you may want to test the compression ratio and speed for your specific
    data.


# Array

The central type. Wraps array data together with any pending lazy operations.

**Creating an `Array`:**

| Function | Description |
|---|---|
| `jix.compact(...)` | Compress any array-like (NumPy array, list, scalar) into a new jix array. This is the primary constructor. |
| `jix.asarray(...)` | Wrap any array-like as an uncompressed jix view, copying only when needed (e.g. from a list). Useful for mixing plain NumPy data with jix arrays in operations. |
| `jix.read_array(...)` | Load a `.jix` file from disk. |

**Reading data from an `Array`:**

The primary output method is `Array.numpy()`, or equivalently `array[...]`. Both accept
the same indexing syntax as NumPy: integers (drop that dim), slices (keep that dim),
`...` (fill remaining dims). Note: slices must have step 1; bounds are checked strictly.

<!-- fmt:off -->
```python
a.numpy()            # full array
a.numpy(0)           # row 0 (integer drops dim 0)
a.numpy(slice(1, 4)) # rows 1-3 (slice keeps dim 0)
a[0, 1:3]            # row 0, columns 1-2 (shorthand)
a[..., -1]           # last column of any-rank array
```
<!-- fmt:on -->

## Mutating arrays

Arrays are immutable by default. Pass `mutable=True` to `jix.compact()`, `Array.plain()` or
`jix.read_array()` to create an array that can be mutated in place with `a[index] = value`,
using the same index syntax as reads:

<!-- fmt:off -->
```python
a = jix.compact(np.zeros((1000, 1000), dtype=np.float32), mutable=True)
a[0] = 1.0                                       # a row, from a scalar
a[10:20, :5] = np.ones((10, 5), dtype=np.float32)
a[:, 0] = jix.compact(np.arange(1000, dtype=np.float32)) * 0.5  # a lazy view, computed while written
```
<!-- fmt:on -->

## Block shape

The block shape has a large impact on both read performance and compression
ratio: only the blocks that overlap a read request are decompressed, so a block shape that
matches your access pattern avoids wasteful work. For example, a `[1, ncols]` block shape
means reading a single row decompresses exactly one block; a `[nrows, 1]` shape is
similarly efficient for column reads. The same holds for mutations of an array.

When no block shape is specified, jix picks one automatically according to the CPU cache sizes.

You can supply an explicit block shape through `params` when constructing an array:

```python
a = jix.compact(data, params={"block_shape": [64, 64]})
```

After shape-changing operations (`reshape`, `permute_dims`, etc.) the original block
layout may no longer match the new access pattern. Consider materializing the array with
`jix.compact(arr, params=...)` to re-encode with a layout suited to the new shape (or `.plain()`).


# Operations

Operations are lazy: the deferred work runs only when you ask for output (`.numpy()`, `[...]`,
`.write_to()`, `jix.compact()`, assigning it into a mutable array, etc.), in a single pass over the
source data, block by block, without intermediate allocations.

<!-- fmt:off -->
```python
# Nothing is read or computed during these calls.
a = jix.read_array("data.jix")
result = (
    a
     .cast("float64")
     .exp()
     .sum(dim=0)
)

# This single call decompresses, transforms, and materializes the pipeline.
out = result.numpy()
```
<!-- fmt:on -->


# Persistence

Arrays are saved to and loaded from `.jix` files. The format stores metadata (shape, dtype,
block layout, codec settings) in a protobuf header followed by the raw compressed block
data.

```python
# Write to a file path.
jix.write_array(a, "data.jix")

# Load back.
b = jix.read_array("data.jix")

# Memory-mapped read: blocks are paged in from disk on demand.
# Fast startup, zero copy, but the file must not be modified while the array is live.
c = jix.read_array("data.jix", mmap=True)
```

`write_array` and `read_array` accept a file path or any seekable binary file-like
object.

**Compatibility:** the `.jix` format may change, but jix guarantees future versions will be able to
read files by earlier versions. Older versions are not guaranteed to read files written by newer
ones.

A key property: **a lazy array can be written directly without fully materializing it in
memory**. The write path compresses block by block, pulling data from the lazy chain on
demand.


# Limits

- Maximum array dimensions: 8.
- Little-endian platforms only.
